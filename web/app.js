/* Cardstock Studio — Fluid Conversational Assistant & Atelier Workbench */
"use strict";

(() => {
  const SIZE_PRESETS = {
    "5x7": { w: 127.0, h: 177.8, label: '5×7" Card' },
    "6in": { w: 152.4, h: 152.4, label: '6×6" Square' },
    "8x8": { w: 203.2, h: 203.2, label: '8×8" Display' },
    "4in": { w: 101.6, h: 101.6, label: '4" Ornament' },
  };

  const PACK_PREVIEW_SWATCHES = {
    Custom_72_Swatch: ["#1B432C", "#C8232C", "#F6F1E3", "#D4962A", "#4E2B18", "#1B2A4A"],
    Autumn_Terracotta: ["#3B2820", "#B85233", "#D69B3A", "#6F8F76", "#F4ECE0"],
    Coastal_Breeze: ["#1B2A4A", "#2B6E7D", "#7FB3B0", "#EFE5CF", "#D96B52"],
    Pastel_Nursery: ["#5E4B63", "#DF9DA4", "#F2DA91", "#8FB2C9", "#F9F7F2"],
    Midnight_Gold: ["#1E2026", "#21375B", "#1E6352", "#D4A94E", "#F5EBD6"],
  };

  const ALLOWED_UPLOAD_MIMES = new Set(["image/png", "image/jpeg", "image/webp"]);
  const ALLOWED_UPLOAD_EXT_RE = /\.(png|jpe?g|webp)$/i;
  const HEX_RE = /^#?[0-9A-Fa-f]{6}$/;
  const THEME_STORAGE_KEY = "cardstock_theme";
  const THEME_CYCLE = ["system", "dark", "light"];
  const THEME_ICONS = {
    system:
      '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 3v18"/><path d="M12 3a9 9 0 0 1 0 18z" fill="currentColor"/></svg>',
    dark:
      '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>',
    light:
      '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/></svg>',
  };

  const $ = (id) => (typeof document !== "undefined" && document.getElementById ? document.getElementById(id) : null);
  const $$ = (sel, root = document) =>
    root && typeof root.querySelectorAll === "function" ? Array.from(root.querySelectorAll(sel)) : [];

  const els = {
    topbar: typeof document !== "undefined" && typeof document.querySelector === "function" ? document.querySelector(".topbar") : null,
    activeSessionPill: $("active-session-pill"),
    activeSessionPillText: $("active-session-pill-text"),
    mcpToggleChatDeckBtn: $("mcp-toggle-chat-deck-btn"),
    newCraftBtn: $("new-craft-btn"),
    toggleProjectsBtn: $("toggle-projects-btn"),
    projectsCountBadge: $("projects-count-badge"),
    savedProjectsStrip: $("saved-projects-strip"),
    savedProjectsFilter: $("saved-projects-filter"),
    savedProjectsList: $("saved-projects-list"),
    refreshProjectsBtn: $("refresh-projects-btn"),
    closeProjectsBtn: $("close-projects-btn"),
    toggleControlsBtn: $("toggle-controls-btn"),
    controlsDrawer: $("studio-controls-drawer"),
    controlsBackdrop: $("controls-backdrop"),
    closeControlsBtn: $("close-controls-btn"),
    themeToggleBtn: $("theme-toggle-btn"),
    themeToggleIcon: $("theme-toggle-icon"),
    themeToggleLabel: $("theme-toggle-label"),
    serverStatusPill: $("server-status-pill"),
    serverStatusText: $("server-status-text"),

    // Chat pane
    atelierMain: $("atelier-main"),
    stagePane: $("stage-pane"),
    revealedControlsCount: $("revealed-controls-count"),
    sidebarControlsSubtitle: $("sidebar-controls-subtitle"),
    sidebarAdvancedSection: $("sidebar-advanced-section"),
    sidebarApplyBar: $("sidebar-apply-bar"),
    sidebarApplySummary: $("sidebar-apply-summary"),
    sidebarApplyBtn: $("sidebar-apply-btn"),
    sidebarResetBtn: $("sidebar-reset-btn"),
    toggleShowAllControlsBtn: $("toggle-show-all-controls-btn"),
    starterInspirationRow: $("starter-inspiration-row"),
    chatBriefStrip: $("chat-brief-strip"),
    stageHeroObjectsBar: $("stage-hero-objects-bar"),
    stageHeroObjectsList: $("stage-hero-objects-list"),
    stageBuildCutBtn: $("stage-build-cut-btn"),
    chatPane: $("chat-pane"),
    chatScroll: $("chat-scroll"),
    chatWelcome: $("chat-welcome"),
    starterIdeaChips: $("starter-idea-chips"),
    welcomeSamplesStrip: $("welcome-samples-strip"),
    chatMessages: $("chat-messages"),
    chatToolActivity: $("chat-tool-activity"),
    toolActivityLabel: $("tool-activity-label"),
    toolActivityDetail: $("tool-activity-detail"),
    toolActivityElapsed: $("tool-activity-elapsed"),
    toolTraceToggleBtn: $("tool-trace-toggle-btn"),
    toolProgressFill: $("tool-progress-fill"),
    toolStagePills: $("tool-stage-pills"),
    toolThinkingDrawer: $("tool-thinking-drawer"),
    toolTraceLog: $("tool-trace-log"),
    toolLivePreviewWrap: $("tool-live-preview-wrap"),
    toolActivityPhysics: $("tool-activity-physics"),
    progressCancelBtn: $("progress-cancel-btn"),
    chatDropHint: $("chat-drop-hint"),
    composerBriefSummary: $("composer-brief-summary"),
    composerControlsLink: $("composer-controls-link"),
    chatQueueTray: $("chat-queue-tray"),
    chatQueueTitle: $("chat-queue-title"),
    chatQueueClearBtn: $("chat-queue-clear-btn"),
    chatQueueList: $("chat-queue-list"),
    chatForm: $("chat-form"),
    chatFileInput: $("chat-file-input"),
    chatUploadBtn: $("chat-upload-btn"),
    chatInput: $("chat-input"),
    chatAgentSendBtn: $("chat-agent-send-btn"),
    chatSendNowBtn: $("chat-send-now-btn"),
    chatSendBtn: $("chat-send-btn"),

    // Visual workbench (right pane)
    projectIdLabel: $("project-id-label"),
    projectVersionBadge: $("project-version-badge"),
    qaCertifiedPill: $("qa-certified-pill"),
    stageSubtitle: $("stage-subtitle"),
    severeBlockerBanner: $("severe-blocker-banner"),
    severeBlockerCount: $("severe-blocker-count"),
    severeBlockerList: $("severe-blocker-list"),
    btnAutofixSevere: $("btn-autofix-severe"),
    lightTableDraft: $("light-table-draft"),
    liveFrameSvgWrap: $("live-frame-svg-wrap"),
    draftPromptPreview: $("draft-prompt-preview"),
    draftSpecPills: $("draft-spec-pills"),
    draftSwatchFan: $("draft-swatch-fan"),
    draftSketchBtn: $("draft-sketch-btn"),
    draftBuildBtn: $("draft-build-btn"),
    visualArtifactStage: $("visual-artifact-stage"),
    stageArtifactTitle: $("stage-artifact-title"),
    stageArtifactCaption: $("stage-artifact-caption"),
    compareSplitBtn: $("compare-split-btn"),
    openArtifactFullLink: $("open-artifact-full-link"),
    stageSingleWrap: $("stage-single-wrap"),
    preview25dImg: $("preview-25d-img"),
    stageCompareWrap: $("stage-compare-wrap"),
    previewSourceImg: $("preview-source-img"),
    previewAdaptedImg: $("preview-adapted-img"),
    stageAdaptationNotes: $("stage-adaptation-notes"),
    adaptationPurityBadge: $("adaptation-purity-badge"),
    adaptationEssenceText: $("adaptation-essence-text"),
    adaptationPlannedSwatches: $("adaptation-planned-swatches"),
    artifactFlipStrip: $("artifact-flip-strip"),

    // 3D, BOM, Blueprint, Export panels
    empty3dHint: $("empty-3d-hint"),
    iframe3dWrap: $("iframe-3d-wrap"),
    preview3dIframe: $("preview-3d-iframe"),
    bomLayers: $("bom-layers"),
    bomMats: $("bom-mats"),
    bomCutTime: $("bom-cut-time"),
    bomSvgKb: $("bom-svg-kb"),
    bomCost: $("bom-cost"),
    bomPenLayers: $("bom-pen-layers"),
    swatchesList: $("swatches-list"),
    resetAllLayerColorsBtn: $("reset-all-layer-colors-btn"),
    layerRecolorBar: $("layer-recolor-bar"),
    layerRecolorSummary: $("layer-recolor-summary"),
    discardLayerSwapsBtn: $("discard-layer-swaps-btn"),
    recolorResetAllBtn: $("recolor-reset-all-btn"),
    applyLayerSwapsBtn: $("apply-layer-swaps-btn"),
    wasmStatusText: $("wasm-status-text"),
    qaChecksGrid: $("qa-checks-grid"),
    emptyBlueprintHint: $("empty-blueprint-hint"),
    blueprintStageWrap: $("blueprint-stage-wrap"),
    openBlueprintFullLink: $("open-blueprint-full-link"),
    blueprintMediaWrap: $("blueprint-media-wrap"),
    previewBlueprintImg: $("preview-blueprint-img"),
    downloadZipBtn: $("download-zip-btn"),
    downloadSvgLink: $("download-svg-link"),
    downloadBlueprintLink: $("download-blueprint-link"),
    exportSevereWarning: $("export-severe-warning"),
    penLayerCount: $("pen-layer-count"),

    // Cricut bridge panel
    previewPanelExport: $("preview-panel-export"),
    cricutExportCard: $("cricut-export-card"),
    cricutStatusPill: $("cricut-status-pill"),
    cricutStatusText: $("cricut-status-text"),
    cricutRefreshStatusBtn: $("cricut-refresh-status-btn"),
    cricutLaunchBridgeBtn: $("cricut-launch-bridge-btn"),
    cricutExportLocalBtn: $("cricut-export-local-btn"),
    cricutSendBtn: $("cricut-send-btn"),
    cricutToggleCutPanelBtn: $("cricut-toggle-cut-panel-btn"),
    cricutFeedback: $("cricut-feedback"),
    cricutCutPanel: $("cricut-cut-panel"),
    cricutCloseCutPanelBtn: $("cricut-close-cut-panel-btn"),
    cricutPhaseBadge: $("cricut-phase-badge"),
    cricutLayerVerifyBadge: $("cricut-layer-verify-badge"),
    cricutVerifyLayersBtn: $("cricut-verify-layers-btn"),
    cricutLayerVerifyDetail: $("cricut-layer-verify-detail"),
    cricutRecommendedMaterial: $("cricut-recommended-material"),
    cricutMatReadout: $("cricut-mat-readout"),
    cricutToolPrompt: $("cricut-tool-prompt"),
    cricutCustomMaterialInput: $("cricut-custom-material-input"),
    cricutApplyMaterialBtn: $("cricut-apply-material-btn"),
    cricutCheckMatLoaded: $("cricut-check-mat-loaded"),
    cricutCheckToolClamped: $("cricut-check-tool-clamped"),
    cricutCheckAreaClear: $("cricut-check-area-clear"),
    cricutActionGoBtn: $("cricut-action-go-btn"),
    cricutActionUnloadBtn: $("cricut-action-unload-btn"),
    cricutActionNextBtn: $("cricut-action-next-btn"),
    cricutActionFinishBtn: $("cricut-action-finish-btn"),

    // Swarm trail
    swarmTrailCard: $("swarm-trail-card"),
    swarmTrailDetails: $("swarm-trail-details"),
    swarmTrailOverview: $("swarm-trail-overview"),
    swarmTrailRounds: $("swarm-trail-rounds"),
    swarmContactSheetWrap: $("swarm-contact-sheet-wrap"),
    swarmContactSheetImg: $("swarm-contact-sheet-img"),

    // Power-user Studio Controls drawer (bi-directionally synced)
    generateForm: $("generate-form"),
    promptInput: $("prompt-input"),
    optimizePromptBtn: $("optimize-prompt-btn"),
    optimizedPromptBox: $("optimized-prompt-box"),
    optimizedPromptText: $("optimized-prompt-text"),
    closeOptimizedBtn: $("close-optimized-btn"),
    modeSelect: $("mode-select"),
    sizeSelect: $("size-select"),
    frameSelect: $("frame-select"),
    filigreeSelect: $("filigree-select"),
    packSelect: $("pack-select"),
    layersSlider: $("layers-slider"),
    layersValue: $("layers-value"),
    bannerTextInput: $("banner-text-input"),
    fontStyleSelect: $("font-style-select"),
    letteringModeNotice: $("lettering-mode-notice"),
    converterSelect: $("converter-select"),
    swarmPersonasSlider: $("swarm-personas-slider"),
    swarmPersonasValue: $("swarm-personas-value"),
    mediumAutonomyToggle: $("medium-autonomy-toggle"),
    enablePenAccentsToggle: $("enable-pen-accents-toggle"),
    orchestrationRoundsSelect: $("orchestration-rounds-select"),
    customPaletteChips: $("custom-palette-chips"),
    customPaletteHint: $("custom-palette-hint"),
    paletteLockedPill: $("palette-locked-pill"),
    clearCustomPaletteBtn: $("clear-custom-palette-btn"),
    customHexPicker: $("custom-hex-picker"),
    customHexInput: $("custom-hex-input"),
    addCustomHexBtn: $("add-custom-hex-btn"),
    toggleSwatchPickerBtn: $("toggle-swatch-picker-btn"),
    swatchPickerDrawer: $("swatch-picker-drawer"),
    swatchSearchInput: $("swatch-search-input"),
    swatchCatalogGrid: $("swatch-catalog-grid"),
    samplesGrid: $("samples-grid"),
    dropzone: $("dropzone"),
    fileInput: $("file-input"),
    uploadPreviewWrap: $("upload-preview-wrap"),
    uploadPreviewImg: $("upload-preview-img"),
    uploadFilename: $("upload-filename"),
    clearUploadBtn: $("clear-upload-btn"),
    geminiKeyInput: $("gemini-key-input"),
    geminiKeyHint: $("gemini-key-hint"),
    generateBtn: $("generate-btn"),
    reconvertBtn: $("reconvert-btn"),
    editForm: $("edit-form"),
    editPromptInput: $("edit-prompt-input"),
    applyEditBtn: $("apply-edit-btn"),
    editFeedback: $("edit-feedback"),
    resumeDrawer: $("resume-drawer"),
    resumeNotesWrap: $("resume-notes-wrap"),
    resumeIterativeNotes: $("resume-iterative-notes"),
    resumeCancelBtn: $("resume-cancel-btn"),
    resumeRunBtn: $("resume-run-btn"),

    toast: $("toast"),
  };

  function defaultDraftSpec() {
    return {
      prompt: "",
      mode: "shadowbox_framed",
      size_preset: "5x7",
      w_mm: 127.0,
      h_mm: 177.8,
      frame_shape: "arch",
      filigree_style: "none",
      pack_theme: "Custom_72_Swatch",
      max_layers: 10,
      custom_text: null,
      converter_id: "semantic_adaptation",
      adaptation_latitude: "balanced",
      allow_multipiece_applique: false,
      enable_pen_accents: false,
      use_semantic_adaptation: true,
      custom_palette: null,
      palette_locked: false,
      palette_finishes: null,
      style_profile: "classic",
      zone_foam_mm: 0.80,
      font_style: "auto",
      lettering_mode: "stencil_cutout",
      ergonomic_preset: "standard",
      time_budget_min: null,
      heirloom_dedication: null,
      heirloom_keepsake_pocket: false,
      personal_inlay_motif: "none",
      swarm_personas: 3,
      medium_autonomy: true,
      max_orchestration_rounds: 3,
    };
  }

  const CONTROL_REGISTRY = {
    size: {
      key: "size",
      label: "Physical Size",
      widget: "select",
      checkpoint: "adapted",
      specFields: ["size_preset", "w_mm", "h_mm"],
      keywords: ["5x7", "6x6", "8x8", "4in", "size", "dimension"],
    },
    mode: {
      key: "mode",
      label: "Craft Mode",
      widget: "select",
      checkpoint: "source",
      specFields: ["mode"],
      keywords: ["shadowbox", "lightbox", "led", "cake topper", "ornament", "photo"],
    },
    style_profile: {
      key: "style_profile",
      label: "Relief Style Profile",
      widget: "segmented",
      checkpoint: "source",
      specFields: ["style_profile", "zone_foam_mm"],
      keywords: ["contour_relief", "contour relief", "tonal ramp", "mandala landscape"],
    },
    frame_shape: {
      key: "frame_shape",
      label: "Frame Aperture",
      widget: "select",
      checkpoint: "layers",
      specFields: ["frame_shape"],
      keywords: ["arch", "oval", "scalloped", "frameless", "frame"],
    },
    filigree_style: {
      key: "filigree_style",
      label: "Corner Filigree",
      widget: "select",
      checkpoint: "layers",
      specFields: ["filigree_style"],
      keywords: ["filigree", "botanical", "mandala", "art deco", "lace"],
    },
    layer_count: {
      key: "layer_count",
      label: "Cardstock Layers",
      widget: "slider",
      checkpoint: "layers",
      specFields: ["max_layers"],
      keywords: ["layer", "layers", "depth", "simplify"],
    },
    palette: {
      key: "palette",
      label: "Cardstock Palette",
      widget: "palette",
      checkpoint: "layers",
      specFields: ["pack_theme", "custom_palette"],
      keywords: ["palette", "color", "swatch", "crimson", "pine", "gold", "hearth"],
    },
    custom_text: {
      key: "custom_text",
      label: "Stencil Plaque",
      widget: "text",
      checkpoint: "layers",
      specFields: ["custom_text"],
      keywords: ["text", "plaque", "banner", "greeting", "stencil"],
    },
    font_style: {
      key: "font_style",
      label: "Typography Font",
      widget: "select",
      checkpoint: "layers",
      specFields: ["font_style"],
      keywords: ["font", "serif", "storybook", "retro", "art deco", "script", "sans"],
    },
    lettering_mode: {
      key: "lettering_mode",
      label: "Lettering Mode",
      widget: "segmented",
      checkpoint: "layers",
      specFields: ["lettering_mode"],
      keywords: ["stencil_cutout", "applique_letters", "loose letters", "applique letters"],
    },
    enable_pen_accents: {
      key: "enable_pen_accents",
      label: "Joy Pen Accents",
      widget: "toggle",
      checkpoint: "adapted",
      specFields: ["enable_pen_accents"],
      keywords: ["pen", "cut-only", "draw"],
    },
    allow_multipiece_applique: {
      key: "allow_multipiece_applique",
      label: "Sheet Topology",
      widget: "segmented",
      checkpoint: "adapted",
      specFields: ["allow_multipiece_applique"],
      keywords: ["applique", "multi-piece", "1-piece"],
    },
    adaptation_fidelity: {
      key: "adaptation_fidelity",
      label: "Adaptation Fidelity",
      widget: "segmented",
      checkpoint: "adapted",
      specFields: ["adaptation_latitude", "converter_id"],
      keywords: ["faithful", "balanced", "bold", "fidelity", "converter"],
    },
    ergonomics: {
      key: "ergonomics",
      label: "Gentle-Hands & Time Budget",
      widget: "panel",
      checkpoint: "adapted",
      specFields: ["ergonomic_preset", "time_budget_min"],
      keywords: ["gentle_hands", "arthritis", "low dexterity", "time budget", "30 min", "45 min", "60 min"],
    },
    heirloom: {
      key: "heirloom",
      label: "Heirloom L00 & Story Inlay",
      widget: "panel",
      checkpoint: "adapted",
      specFields: ["personal_inlay_motif", "heirloom_dedication", "heirloom_keepsake_pocket"],
      keywords: ["heirloom", "dedication", "colophon", "keepsake pocket", "inlay", "dog", "cat", "cardinal", "moon", "pine"],
    },
  };

  const state = {
    hasGeminiKey: false,
    converters: [],
    samples: [],
    projects: [],
    swatchCatalog: [],
    swatchHexToName: {},
    currentProject: null,
    draftSpec: defaultDraftSpec(),
    committedSpec: null,
    revealedControls: new Set(),
    justAddedControls: new Set(),
    dirtyControls: new Set(),
    showAllControls: false,
    sidebarOpen: false,
    heroObjects: [],
    chatHistory: [],
    selectedSampleId: null,
    uploadedFile: null,
    uploadPreviewUrl: null,
    sourceTab: "gallery",
    activePreviewTab: "25d",
    focusedArtifactKey: "preview_25d",
    compareSplitMode: false,
    customPalette: [],
    pendingLayerSwaps: {},
    activeSwapLayerIdx: null,
    activeResumeCheckpoint: null,
    busy: false,
    abortController: null,
    chatTurnAbortController: null,
    messageQueue: [],
    nextQueueId: 1,
    immediateSteerMessage: null,
    immediateSteerRegions: null,
    queueDrainTimer: null,
    activeTrace: null,
    traceExpanded: true,
    elapsedTimer: null,
    elapsedStartMs: 0,
    requestSeq: 0,
    optimizeSeq: 0,
    renderNonce: 0,
    preferredConverterId: null,
    cricutStatus: null,
    cricutPollTimer: null,
    cricutGoControlEnabled: false,
    readinessCache: {},
    vmChatBadgeEls: [],
    vmPreflightEls: null,
    themePref: "system",
    lightTablePeekOpen: false,
    toastTimer: null,
  };

  let instruments = null;

  /* ------------------------------------------------------------------
   * System-Default + Toggleable Archival Dark Mode
   * ------------------------------------------------------------------ */

  function readStoredThemePref() {
    try {
      if (typeof localStorage !== "undefined" && localStorage && typeof localStorage.getItem === "function") {
        const val = localStorage.getItem(THEME_STORAGE_KEY);
        if (val === "dark" || val === "light" || val === "system") return val;
      }
    } catch (_e) {
      // Ignore storage access restrictions or minimal test VMs
    }
    return "system";
  }

  function writeStoredThemePref(pref) {
    try {
      if (typeof localStorage !== "undefined" && localStorage && typeof localStorage.setItem === "function") {
        localStorage.setItem(THEME_STORAGE_KEY, pref);
      }
    } catch (_e) {
      // Ignore storage errors
    }
    if (IS_MCP_APP_HOST) {
      mcpCallServerTool("vibecut_app_save_ui_prefs", { theme_pref: pref }).catch(() => {});
    }
  }

  function systemPrefersDark() {
    try {
      if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
        return Boolean(window.matchMedia("(prefers-color-scheme: dark)").matches);
      }
    } catch (_e) {
      // Ignore in minimal VMs
    }
    return false;
  }

  function applyThemePref(pref, persist = false) {
    const clean = pref === "dark" || pref === "light" ? pref : "system";
    state.themePref = clean;
    if (persist) writeStoredThemePref(clean);

    const rootEl = typeof document !== "undefined" ? document.documentElement : null;
    if (rootEl) {
      if (clean === "dark" || clean === "light") {
        if (rootEl.dataset) rootEl.dataset.theme = clean;
        else if (typeof rootEl.setAttribute === "function") rootEl.setAttribute("data-theme", clean);
      } else {
        if (rootEl.dataset) delete rootEl.dataset.theme;
        if (typeof rootEl.removeAttribute === "function") rootEl.removeAttribute("data-theme");
      }
    }

    const labelMap = { system: "Auto", dark: "Dark", light: "Light" };
    const nextPref = THEME_CYCLE[(THEME_CYCLE.indexOf(clean) + 1) % THEME_CYCLE.length];
    const resolvedHint = clean === "system" ? `Auto (${systemPrefersDark() ? "Dark" : "Light"})` : labelMap[clean];

    if (els.themeToggleIcon) els.themeToggleIcon.innerHTML = THEME_ICONS[clean] || THEME_ICONS.system;
    if (els.themeToggleLabel) els.themeToggleLabel.textContent = labelMap[clean] || "Auto";
    if (els.themeToggleBtn) {
      const tip = `Color theme: ${resolvedHint} — click for ${labelMap[nextPref]}`;
      els.themeToggleBtn.title = tip;
      els.themeToggleBtn.setAttribute("aria-label", tip);
    }
  }

  function initThemeSync() {
    applyThemePref(readStoredThemePref(), false);
    try {
      if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
        const mq = window.matchMedia("(prefers-color-scheme: dark)");
        const onChange = () => {
          if (state.themePref === "system") applyThemePref("system", false);
        };
        if (typeof mq.addEventListener === "function") mq.addEventListener("change", onChange);
        else if (typeof mq.addListener === "function") mq.addListener(onChange);
      }
    } catch (_e) {
      // Ignore in non-browser environments
    }
  }

  function safeFocus(el) {
    if (!el || typeof el.focus !== "function") return;
    if (
      typeof window !== "undefined" &&
      window.origin === "null" &&
      typeof navigator !== "undefined" &&
      navigator.userActivation &&
      !navigator.userActivation.isActive
    ) {
      return;
    }
    el.focus();
  }

  function safeStr(val, fallback = "") {
    if (typeof val === "string") return val;
    if (typeof val === "number" || typeof val === "boolean") return String(val);
    return fallback;
  }

  function finiteNum(val, fallback, lo = -Infinity, hi = Infinity) {
    const n = typeof val === "number" ? val : typeof val === "string" && val.trim() ? Number(val) : NaN;
    return Number.isFinite(n) ? Math.max(lo, Math.min(hi, n)) : fallback;
  }

  function sanitizeSafeUrl(rawUrl, { allowDataRaster = false } = {}) {
    if (typeof rawUrl !== "string") return "";
    const trimmed = rawUrl.trim();
    if (!trimmed || /[\u0000-\u001F\u007F]/.test(trimmed)) return "";
    if (allowDataRaster && /^data:image\/(?:png|jpe?g|webp|gif);base64,[A-Za-z0-9+/=\s]+$/i.test(trimmed)) {
      return trimmed;
    }
    if (/^(?:https?:\/\/|blob:|\/(?!\/))/i.test(trimmed)) {
      return trimmed;
    }
    if (!/^[A-Za-z][A-Za-z0-9+.-]*:/.test(trimmed) && !trimmed.startsWith("//")) {
      return trimmed;
    }
    return "";
  }

  function formatProjectTitle(proj, maxLen = 42) {
    if (!proj || typeof proj !== "object") return "VIBECUT // 1:1 LIGHT TABLE";
    const rawPrompt = safeStr(proj.spec && typeof proj.spec === "object" ? proj.spec.prompt : "").replace(/\s+/g, " ").trim();
    if (rawPrompt && rawPrompt.length >= 3) {
      const cleaned = rawPrompt
        .replace(/^(?:i want to make |please |create |make |design |build )?(?:a |an )?/i, "")
        .trim();
      const base = cleaned || rawPrompt;
      const titled = base.charAt(0).toUpperCase() + base.slice(1);
      if (titled.length <= maxLen) return titled;
      const cut = titled.slice(0, maxLen - 1);
      const lastSp = cut.lastIndexOf(" ");
      const trimmed = (lastSp > 14 ? cut.slice(0, lastSp) : cut)
        .replace(/(?:\s+(?:with|and|or|of|in|on|for|to|a|an|the))+$/i, "")
        .replace(/[,.;:\s]+$/, "");
      return `${trimmed || cut.trim()}…`;
    }
    const pid = safeStr(proj.project_id).trim();
    if (!pid) return "Active Craft";
    const slug = pid
      .replace(/^(?:proj|craft|draft|sb)_/i, "")
      .replace(/^hol_\d+_/i, "")
      .replace(/_[0-9a-f]{6,10}$/i, "")
      .replace(/[_-]+/g, " ")
      .trim();
    if (!slug) return pid;
    return slug.replace(/\b\w/g, (ch) => ch.toUpperCase());
  }

  function setSessionPill(label, tooltip = "") {
    if (els.activeSessionPillText) {
      els.activeSessionPillText.textContent = label;
    } else if (els.activeSessionPill) {
      els.activeSessionPill.textContent = label;
    }
    if (els.activeSessionPill) {
      els.activeSessionPill.title = tooltip || label;
    }
  }

  /* ------------------------------------------------------------------
   * Helpers: Errors, Cache-Busting, Toast, Clipboard, Formatting
   * ------------------------------------------------------------------ */

  function formatApiErrorDetail(payload, fallback = "Request failed.") {
    if (!payload) return fallback;
    if (typeof payload === "string") return payload;
    const d = payload.detail !== undefined ? payload.detail : payload.error || payload.message;
    if (typeof d === "string" && d.trim()) return d.trim();
    if (Array.isArray(d)) {
      const parts = d
        .map((item) => {
          if (typeof item === "string") return item;
          if (item && typeof item === "object") {
            const loc = Array.isArray(item.loc) && item.loc.length ? `${item.loc[item.loc.length - 1]}: ` : "";
            return `${loc}${item.msg || item.message || JSON.stringify(item)}`;
          }
          return String(item);
        })
        .filter(Boolean);
      if (parts.length) return parts.join("; ");
    }
    if (d && typeof d === "object") {
      return d.message || d.msg || d.error || fallback;
    }
    return fallback;
  }

  function showToast(msg, variant = "info", durationMs = 4200) {
    if (!els.toast) return;
    els.toast.textContent = safeStr(msg);
    els.toast.classList.remove("hidden", "toast--error", "toast--success");
    if (variant === "error") els.toast.classList.add("toast--error");
    if (variant === "success") els.toast.classList.add("toast--success");
    if (state.toastTimer) clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => {
      if (els.toast) els.toast.classList.add("hidden");
    }, durationMs);
  }

  function withCacheBust(url, version, nonce = state.renderNonce) {
    const clean = sanitizeSafeUrl(url);
    if (!clean) return "";
    const sep = clean.includes("?") ? "&" : "?";
    return `${clean}${sep}v=${encodeURIComponent(safeStr(version, "1") || "1")}&cb=${encodeURIComponent(nonce)}`;
  }

  function withDownloadParam(url) {
    const clean = sanitizeSafeUrl(url);
    if (!clean) return "#";
    const sep = clean.includes("?") ? "&" : "?";
    return `${clean}${sep}download=1`;
  }

  function normalizeHex(raw) {
    const s = safeStr(raw).trim();
    if (!HEX_RE.test(s)) return null;
    return `#${s.replace(/^#/, "").toUpperCase()}`;
  }

  function swatchName(hex) {
    const norm = normalizeHex(hex);
    if (!norm) return safeStr(hex);
    return state.swatchHexToName[norm] || norm;
  }

  function inferProjectStage(proj) {
    if (!proj || typeof proj !== "object") return "none";
    const files = proj.files || {};
    if (proj.qa_overall === "PASS" || proj.qa_overall === "FAIL" || (files.cricut_svg && files.preview_25d)) {
      return "built";
    }
    if (proj.stage === "adapted" || files.adapted_img) return "adapted";
    if (proj.stage === "source" || files.source_img) return "source";
    return "none";
  }

  function sizePresetFromDims(w, h) {
    const wf = Number(w || 127);
    const hf = Number(h || 177.8);
    for (const [k, v] of Object.entries(SIZE_PRESETS)) {
      if (Math.abs(v.w - wf) <= 1.5 && Math.abs(v.h - hf) <= 1.5) return k;
    }
    return "custom";
  }

  function formatBriefLine(spec) {
    const sp = spec || state.draftSpec;
    const preset = sp.size_preset || sizePresetFromDims(sp.w_mm, sp.h_mm);
    const sizeLbl = SIZE_PRESETS[preset] ? SIZE_PRESETS[preset].label : `${Math.round(sp.w_mm || 127)}×${Math.round(sp.h_mm || 178)} mm`;
    const frameLbl = sp.frame_shape && sp.frame_shape !== "none" ? `${sp.frame_shape[0].toUpperCase()}${sp.frame_shape.slice(1)} Frame` : "Frameless";
    const cutLbl = sp.enable_pen_accents ? "Joy Pen" : "Cut-Only";
    return `${sizeLbl} · ${frameLbl} · ${sp.max_layers || 10} layers · ${cutLbl}`;
  }

  /* ------------------------------------------------------------------
   * DRY MCP App Host Transport Adapter (Active ONLY outside http(s): inside iframe)
   * ------------------------------------------------------------------ */

  const IS_MCP_APP_HOST =
    typeof window !== "undefined" &&
    window.location &&
    ((window.location.protocol !== "http:" && window.location.protocol !== "https:") || window.origin === "null") &&
    typeof window.parent !== "undefined" &&
    window.parent !== null &&
    window.parent !== window;

  const SAFE_HOST_CSS_VAR_NAME_RE = /^--[A-Za-z0-9_-]{1,64}$/;
  const PROTECTED_INTERNAL_CSS_VAR_RE =
    /^--(?:vc-|pine|crimson|danger-|brass|plum-|paper-|ink-|mat-|radius-|topbar-h|callout-|shadow-|font-|desk-|code-|toast-|svg-|drawer-|hover-|hairline-|caption-|shell-|drop-|backdrop-|stage-)/i;
  const UNSAFE_CSS_VAR_VALUE_RE = /[;{}<>\\\r\n\u0000-\u001F]|url\s*\(|expression\s*\(|@import|javascript:|vbscript:|data:/i;

  const mcpBridge = {
    initialized: false,
    initPromise: null,
    listenerAttached: false,
    nextId: 1,
    pending: new Map(),
    hostCapabilities: {},
    hostContext: null,
    artifactCache: new Map(),
    blobUrls: [],
  };

  function getHostCapabilities() {
    const caps = mcpBridge.hostCapabilities;
    return caps && typeof caps === "object" && !Array.isArray(caps) ? caps : {};
  }

  function applyMcpHostContext(ctx) {
    if (!ctx || typeof ctx !== "object" || Array.isArray(ctx)) return;
    mcpBridge.hostContext = ctx;
    if (ctx.theme === "dark" || ctx.theme === "light") {
      applyThemePref(ctx.theme, false);
    }
    const vars = ctx.styles && typeof ctx.styles === "object" ? ctx.styles.variables : null;
    const rootEl = typeof document !== "undefined" ? document.documentElement : null;
    if (
      vars &&
      typeof vars === "object" &&
      !Array.isArray(vars) &&
      rootEl &&
      rootEl.style &&
      typeof rootEl.style.setProperty === "function"
    ) {
      Object.keys(vars).slice(0, 128).forEach((k) => {
        if (
          typeof k === "string" &&
          SAFE_HOST_CSS_VAR_NAME_RE.test(k) &&
          !PROTECTED_INTERNAL_CSS_VAR_RE.test(k) &&
          typeof vars[k] === "string" &&
          vars[k].length <= 256 &&
          !UNSAFE_CSS_VAR_VALUE_RE.test(vars[k])
        ) {
          rootEl.style.setProperty(k, vars[k]);
        }
      });
    }
  }

  function mcpSendRaw(msg) {
    if (!IS_MCP_APP_HOST) return;
    window.parent.postMessage(msg, "*");
  }

  function mcpRequest(method, params = {}) {
    if (!IS_MCP_APP_HOST) return Promise.reject(new Error("Not inside MCP App host"));
    const id = mcpBridge.nextId++;
    if (mcpBridge.pending.size >= 256) {
      const oldestKey = mcpBridge.pending.keys().next().value;
      const stale = mcpBridge.pending.get(oldestKey);
      mcpBridge.pending.delete(oldestKey);
      if (stale) stale.reject(new Error("MCP RPC queue overflow — evicted stale request"));
    }
    return new Promise((resolve, reject) => {
      mcpBridge.pending.set(id, { resolve, reject });
      mcpSendRaw({ jsonrpc: "2.0", id, method, params });
    });
  }

  function handleMcpToolResultNotification(result) {
    if (!result || typeof result !== "object" || Array.isArray(result)) return;
    const sc = result.structuredContent;
    if (!sc || typeof sc !== "object" || Array.isArray(sc)) return;
    if (Array.isArray(sc.projects)) {
      state.projects = sc.projects
        .filter((p) => p && typeof p === "object" && !Array.isArray(p) && typeof p.project_id === "string" && p.project_id.trim())
        .slice(0, 200);
      renderSavedProjectsList();
    }
    if (Array.isArray(sc.samples)) {
      state.samples = sc.samples
        .filter((s) => s && typeof s === "object" && !Array.isArray(s) && typeof s.id === "string" && s.id.trim())
        .slice(0, 200);
      renderSamplesGrid();
    }
    if (Array.isArray(sc.converters)) {
      state.converters = sc.converters
        .filter((c) => c && typeof c === "object" && !Array.isArray(c) && typeof c.id === "string" && c.id.trim())
        .slice(0, 50);
    }
    if (sc.ui_prefs && typeof sc.ui_prefs === "object" && !Array.isArray(sc.ui_prefs)) {
      if (sc.ui_prefs.theme_pref === "dark" || sc.ui_prefs.theme_pref === "light" || sc.ui_prefs.theme_pref === "system") {
        applyThemePref(sc.ui_prefs.theme_pref, false);
      }
      if (instruments && typeof instruments.applySavedUiPrefs === "function") {
        instruments.applySavedUiPrefs(sc.ui_prefs);
      }
    }
    const proj = sc.project || sc.bundle;
    if (
      proj &&
      typeof proj === "object" &&
      !Array.isArray(proj) &&
      typeof proj.project_id === "string" &&
      proj.project_id.trim()
    ) {
      renderProject(proj);
      hydrateChatForLoadedProject(proj);
    }
  }

  function attachMcpMessageListenerOnce() {
    if (mcpBridge.listenerAttached || typeof window === "undefined") return;
    mcpBridge.listenerAttached = true;
    window.addEventListener("message", (event) => {
      try {
        const msg = event && event.data;
        if (!msg || typeof msg !== "object" || Array.isArray(msg) || msg.jsonrpc !== "2.0") return;

        if (
          (typeof msg.id === "number" || typeof msg.id === "string") &&
          (Object.prototype.hasOwnProperty.call(msg, "result") || Object.prototype.hasOwnProperty.call(msg, "error"))
        ) {
          const entry = mcpBridge.pending.get(msg.id);
          if (entry) {
            mcpBridge.pending.delete(msg.id);
            if (msg.error != null && msg.error !== false) {
              const errMsg =
                typeof msg.error === "object"
                  ? safeStr(msg.error.message, "MCP host RPC error") || "MCP host RPC error"
                  : safeStr(msg.error, "MCP host RPC error") || "MCP host RPC error";
              const err = new Error(errMsg);
              if (typeof msg.error === "object" && (typeof msg.error.code === "number" || typeof msg.error.code === "string")) {
                err.code = msg.error.code;
              }
              entry.reject(err);
            } else {
              entry.resolve(msg.result);
            }
          }
          return;
        }

        if ((typeof msg.id === "number" || typeof msg.id === "string") && msg.method === "ping") {
          mcpSendRaw({ jsonrpc: "2.0", id: msg.id, result: {} });
          return;
        }

        const paramsObj = msg.params && typeof msg.params === "object" && !Array.isArray(msg.params) ? msg.params : {};
        if (msg.method === "ui/notifications/host-context-changed") {
          applyMcpHostContext(paramsObj);
        } else if (msg.method === "ui/notifications/tool-input") {
          const args =
            paramsObj.arguments && typeof paramsObj.arguments === "object" && !Array.isArray(paramsObj.arguments)
              ? paramsObj.arguments
              : {};
          const promptTxt = safeStr(args.prompt);
          if (promptTxt && !state.currentProject) {
            state.draftSpec.prompt = promptTxt;
            syncControlsFromDraftSpec(state.draftSpec);
          }
        } else if (msg.method === "ui/notifications/tool-result") {
          handleMcpToolResultNotification(paramsObj);
        }
      } catch (_e) {
        // Resiliently drop malformed cross-frame structured-clone fuzz payloads
      }
    });
  }

  function initMcpAppBridge() {
    if (!IS_MCP_APP_HOST) return Promise.resolve(null);
    attachMcpMessageListenerOnce();
    if (mcpBridge.initialized) return Promise.resolve(mcpBridge.hostContext);
    if (mcpBridge.initPromise) return mcpBridge.initPromise;

    mcpBridge.initPromise = mcpRequest("ui/initialize", {
      protocolVersion: "2026-01-26",
      appInfo: { name: "VibeCut", version: "1.0.0" },
      appCapabilities: {},
    })
      .then((res) => {
        mcpBridge.initialized = true;
        const caps = res && typeof res === "object" ? res.hostCapabilities : null;
        mcpBridge.hostCapabilities = caps && typeof caps === "object" && !Array.isArray(caps) ? caps : {};
        applyMcpHostContext((res && typeof res === "object" && res.hostContext) || {});
        syncComposerBusyAndQueueUi();
        mcpSendRaw({ jsonrpc: "2.0", method: "ui/notifications/initialized", params: {} });
        return res;
      })
      .catch((err) => {
        mcpBridge.initPromise = null;
        throw err;
      });
    return mcpBridge.initPromise;
  }

  async function mcpCallServerTool(name, args = {}) {
    await initMcpAppBridge();
    const res = await mcpRequest("tools/call", { name, arguments: args || {} });
    if (res && typeof res === "object" && res.isError) {
      const firstBlock = Array.isArray(res.content) && res.content[0] && typeof res.content[0] === "object" ? res.content[0] : null;
      const txt = safeStr(firstBlock && firstBlock.text, "Tool error") || "MCP tool failed";
      const err = new Error(txt);
      if (res.structuredContent && typeof res.structuredContent === "object") {
        err.payload = res.structuredContent;
        if (res.structuredContent.status_code) err.status = res.structuredContent.status_code;
      }
      throw err;
    }
    if (res && typeof res === "object" && res.structuredContent !== undefined) return res.structuredContent;
    if (res && typeof res === "object" && Array.isArray(res.content) && res.content[0] && typeof res.content[0].text === "string") {
      try {
        return JSON.parse(res.content[0].text);
      } catch (_e) {
        return { text: res.content[0].text };
      }
    }
    return res && typeof res === "object" ? res : {};
  }

  async function mcpSendHostMessage(text) {
    if (!IS_MCP_APP_HOST || !getHostCapabilities().message) return null;
    await initMcpAppBridge();
    return mcpRequest("ui/message", {
      role: "user",
      content: [{ type: "text", text: String(text || "") }],
    });
  }

  async function mcpUpdateModelContext(blocks) {
    if (!IS_MCP_APP_HOST || !getHostCapabilities().updateModelContext) return null;
    await initMcpAppBridge();
    return mcpRequest("ui/update-model-context", { content: Array.isArray(blocks) ? blocks : [] });
  }

  function parseApiArtifactRef(rawUrl) {
    if (!rawUrl || typeof rawUrl !== "string") return null;
    const clean = rawUrl.split("?")[0];
    const mProj = clean.match(/^\/api\/projects\/([^/]+)\/files\/([^/]+)$/);
    if (mProj) {
      return { kind: "project", project_id: decodeURIComponent(mProj[1]), filename: decodeURIComponent(mProj[2]) };
    }
    const mSamp = clean.match(/^\/api\/samples\/([^/]+)$/);
    if (mSamp) {
      return { kind: "sample", sample_filename: decodeURIComponent(mSamp[1]) };
    }
    return null;
  }

  function applyMediaUrl(imgEl, url) {
    const safeUrl = sanitizeSafeUrl(url, { allowDataRaster: true });
    if (!imgEl || !safeUrl) return;
    if (!IS_MCP_APP_HOST) {
      imgEl.src = safeUrl;
      return;
    }
    const ref = parseApiArtifactRef(safeUrl);
    if (!ref) {
      imgEl.src = safeUrl;
      return;
    }
    const cacheKey = `${safeUrl}`;
    const cached = mcpBridge.artifactCache.get(cacheKey);
    if (cached) {
      imgEl.src = cached;
      return;
    }
    imgEl.dataset.mcpPendingUrl = cacheKey;
    mcpCallServerTool("vibecut_app_read_artifact", { ...ref, mode: "data_uri" })
      .then((res) => {
        const cleanUri = sanitizeSafeUrl(res && res.data_uri, { allowDataRaster: true });
        if (cleanUri) {
          mcpBridge.artifactCache.set(cacheKey, cleanUri);
          if (imgEl.dataset.mcpPendingUrl === cacheKey) {
            imgEl.src = cleanUri;
          }
        }
      })
      .catch(() => {});
  }

  function load3dExplorerIntoIframe(iframeEl, url) {
    const safeUrl = sanitizeSafeUrl(url);
    if (!iframeEl || !safeUrl) return;
    if (!IS_MCP_APP_HOST) {
      iframeEl.src = safeUrl;
      return;
    }
    const ref = parseApiArtifactRef(safeUrl);
    if (!ref) return;
    iframeEl.removeAttribute("src");
    mcpCallServerTool("vibecut_app_read_artifact", { ...ref, mode: "text" })
      .then((res) => {
        if (res && typeof res.text === "string") {
          iframeEl.srcdoc = res.text;
        }
      })
      .catch(() => {});
  }

  async function triggerMcpDownload(url, fallbackName = "cardstock_artifact") {
    const ref = parseApiArtifactRef(url);
    if (!ref) return;
    try {
      const parts = [];
      let offset = 0;
      let mimeType = "application/octet-stream";
      let dlName = ref.filename || fallbackName;
      for (let guard = 0; guard < 32; guard++) {
        const res = await mcpCallServerTool("vibecut_app_read_artifact", { ...ref, mode: "base64", offset });
        if (!res || !res.base64) break;
        if (res.mime_type) mimeType = res.mime_type;
        if (res.download_name) dlName = res.download_name;
        const bin = atob(res.base64);
        const bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        parts.push(bytes);
        if (!res.has_more || res.next_offset == null || res.next_offset <= offset) break;
        offset = res.next_offset;
      }
      if (!parts.length) return;
      const blob = new Blob(parts, { type: mimeType });
      const blobUrl = URL.createObjectURL(blob);
      mcpBridge.blobUrls.push(blobUrl);
      const a = document.createElement("a");
      a.href = blobUrl;
      a.download = dlName;
      document.body.appendChild(a);
      a.click();
      a.remove();
    } catch (err) {
      showToast((err && err.message) || "Download failed in MCP App view.", "error");
    }
  }

  function readFileAsBase64(file) {
    return new Promise((resolve, reject) => {
      const fr = new FileReader();
      fr.onload = () => {
        const s = String(fr.result || "");
        const idx = s.indexOf(",");
        resolve(idx >= 0 ? s.slice(idx + 1) : s);
      };
      fr.onerror = () => reject(new Error("Could not read local file."));
      fr.readAsDataURL(file);
    });
  }

  async function mcpApiFetch(url, opts = {}) {
    const clean = String(url || "").split("?")[0];
    let bodyObj = {};
    if (opts && opts.body && typeof opts.body === "string") {
      try {
        bodyObj = JSON.parse(opts.body);
      } catch (_e) {
        bodyObj = {};
      }
    }
    if (clean === "/api/health") return mcpCallServerTool("vibecut_app_get_state", { action: "health" });
    if (clean === "/api/samples") return mcpCallServerTool("vibecut_app_get_state", { action: "samples" });
    if (clean === "/api/projects") return mcpCallServerTool("vibecut_app_get_state", { action: "projects" });
    if (clean === "/api/swatches") return mcpCallServerTool("vibecut_app_get_state", { action: "swatches" });
    if (clean === "/api/chat/turn") return mcpCallServerTool("vibecut_app_studio_action", { action: "chat_turn", payload: bodyObj });
    if (clean === "/api/optimize-prompt") return mcpCallServerTool("vibecut_app_studio_action", { action: "optimize_prompt", payload: bodyObj });
    if (clean === "/api/maker-suite/preview") return mcpCallServerTool("vibecut_app_studio_action", { action: "maker_suite_preview", payload: bodyObj });
    if (clean === "/api/cricut/status") return mcpCallServerTool("vibecut_export_or_send_cricut", { action: "status" });
    if (clean === "/api/cricut/cut-state") return mcpCallServerTool("vibecut_export_or_send_cricut", { action: "cut_state" });
    if (clean === "/api/cricut/launch-bridge") return mcpCallServerTool("vibecut_export_or_send_cricut", { action: "launch_bridge", confirmed_by_user: true, ...bodyObj });
    if (clean === "/api/cricut/select-material") return mcpCallServerTool("vibecut_export_or_send_cricut", { action: "select_material", confirmed_by_user: true, ...bodyObj });
    if (clean === "/api/cricut/verify-layers") return mcpCallServerTool("vibecut_export_or_send_cricut", { action: "verify_layers", confirmed_by_user: true, ...bodyObj });
    if (clean === "/api/cricut/mat-action") {
      const { action: matAct, ...rest } = bodyObj;
      return mcpCallServerTool("vibecut_export_or_send_cricut", {
        confirmed_by_user: true,
        ...rest,
        action: "mat_action",
        mat_action: matAct || bodyObj.mat_action,
      });
    }
    if (clean === "/api/chat/upload" && opts && opts.body && typeof FormData !== "undefined" && opts.body instanceof FormData) {
      const f = opts.body.get("file");
      const b64 = f ? await readFileAsBase64(f) : "";
      let spObj = {};
      try { spObj = JSON.parse(opts.body.get("spec_json") || "{}"); } catch (_e) {}
      return mcpCallServerTool("vibecut_app_upload_source", {
        filename: (f && f.name) || "upload.png",
        image_base64: b64,
        prompt: String(opts.body.get("prompt") || ""),
        spec: spObj,
      });
    }
    if ((clean === "/api/generate" || clean === "/api/generate/stream") && opts && opts.body) {
      if (typeof FormData !== "undefined" && opts.body instanceof FormData) {
        const f = opts.body.get("file");
        const b64 = f ? await readFileAsBase64(f) : "";
        const spObj = {};
        for (const [k, v] of opts.body.entries()) {
          if (k === "file" || k === "api_key") continue;
          if (v === "true" || v === "false") spObj[k] = v === "true";
          else if ((k === "custom_palette" || k === "palette_finishes") && typeof v === "string") {
            try { spObj[k] = JSON.parse(v); } catch (_e) {}
          } else if (k === "max_layers" || k === "swarm_personas" || k === "max_orchestration_rounds") {
            spObj[k] = Number(v);
          } else if (k === "zone_foam_mm") {
            spObj[k] = Number(v);
          } else if (v !== "") {
            spObj[k] = v;
          }
        }
        const up = await mcpCallServerTool("vibecut_app_upload_source", {
          filename: (f && f.name) || "upload.png",
          image_base64: b64,
          prompt: String(spObj.prompt || ""),
          spec: spObj,
        });
        const pid = up && (up.project_id || (up.project && up.project.project_id));
        const res = await mcpCallServerTool("vibecut_compile_and_audit", { project_id: pid, spec_updates: spObj });
        return { bundle: (res && (res.bundle || res.project)) || up.project, project: res && res.project };
      }
      const res = await mcpCallServerTool("vibecut_app_studio_action", { action: "stage", payload: { stage: "build", ...bodyObj } });
      return { bundle: (res && (res.project || res.bundle)) || res, ...(res || {}) };
    }
    const mRead = clean.match(/^\/api\/projects\/([^/]+)\/readiness$/);
    if (mRead) return mcpCallServerTool("vibecut_app_get_state", { action: "readiness", project_id: decodeURIComponent(mRead[1]) });
    const mMaker = clean.match(/^\/api\/projects\/([^/]+)\/maker-suite$/);
    if (mMaker) return mcpCallServerTool("vibecut_app_get_state", { action: "maker_suite", project_id: decodeURIComponent(mMaker[1]) });
    const mSend = clean.match(/^\/api\/projects\/([^/]+)\/cricut\/send$/);
    if (mSend) return mcpCallServerTool("vibecut_export_or_send_cricut", { action: "send_to_design_space", project_id: decodeURIComponent(mSend[1]), confirmed_by_user: true, ...bodyObj });
    const mExp = clean.match(/^\/api\/projects\/([^/]+)\/export-local$/);
    if (mExp) return mcpCallServerTool("vibecut_export_or_send_cricut", { action: "export_local", project_id: decodeURIComponent(mExp[1]), ...bodyObj });
    const mAnn = clean.match(/^\/api\/projects\/([^/]+)\/annotations$/);
    if (mAnn) return mcpCallServerTool("vibecut_app_studio_action", { action: "save_annotations", project_id: decodeURIComponent(mAnn[1]), payload: bodyObj });
    const mTrace = clean.match(/^\/api\/projects\/([^/]+)\/files\/([^/]+)$/);
    if (mTrace) {
      const fn = decodeURIComponent(mTrace[2]);
      const readMode = /\.(?:svg|html|txt)$/i.test(fn) ? "text" : "json";
      return mcpCallServerTool("vibecut_app_read_artifact", { project_id: decodeURIComponent(mTrace[1]), filename: fn, mode: readMode });
    }
    const mRes = clean.match(/^\/api\/projects\/([^/]+)\/resume(?:\/stream)?$/);
    if (mRes) return mcpCallServerTool("vibecut_recolor_or_resume", { project_id: decodeURIComponent(mRes[1]), ...bodyObj });
    const mRec = clean.match(/^\/api\/projects\/([^/]+)\/recolor-layers(?:\/stream)?$/);
    if (mRec) return mcpCallServerTool("vibecut_recolor_or_resume", { project_id: decodeURIComponent(mRec[1]), recolor_only: true, ...bodyObj });
    const mReconv = clean.match(/^\/api\/projects\/([^/]+)\/reconvert(?:\/stream)?$/);
    if (mReconv) return mcpCallServerTool("vibecut_app_studio_action", { action: "reconvert", project_id: decodeURIComponent(mReconv[1]), payload: bodyObj });
    const mStage = clean.match(/^\/api\/projects\/(?:([^/]+)\/)?stage(?:\/stream)?$/);
    if (mStage) return mcpCallServerTool("vibecut_app_studio_action", { action: "stage", project_id: mStage[1] ? decodeURIComponent(mStage[1]) : bodyObj.project_id || null, payload: bodyObj });
    const mProj = clean.match(/^\/api\/projects\/([^/]+)$/);
    if (mProj) return mcpCallServerTool("vibecut_app_get_state", { action: "project", project_id: decodeURIComponent(mProj[1]) });
    throw new Error(`Unsupported MCP App API route: ${clean}`);
  }

  async function apiFetch(url, opts = {}) {
    if (IS_MCP_APP_HOST) {
      return mcpApiFetch(url, opts);
    }
    const resp = await fetch(url, opts);
    let data = null;
    try {
      data = await resp.json();
    } catch (_e) {
      data = null;
    }
    if (!resp.ok) {
      const msg = formatApiErrorDetail(data, `HTTP ${resp.status}`);
      const err = new Error(msg);
      err.status = resp.status;
      err.payload = data;
      throw err;
    }
    return data;
  }

  async function fetchArtifactText(url, version = 1) {
    const targetUrl = withCacheBust(url, version);
    if (IS_MCP_APP_HOST) {
      const res = await mcpApiFetch(targetUrl);
      return (res && typeof res.text === "string" ? res.text : "") || "";
    }
    const resp = await fetch(targetUrl);
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} loading ${url}`);
    }
    return await resp.text();
  }

  async function copyToClipboard(text) {
    if (!text) return false;
    try {
      if (navigator && navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        await navigator.clipboard.writeText(text);
        return true;
      }
    } catch (_e) {
      // Fallback below
    }
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      if (ta.style) {
        ta.style.position = "fixed";
        ta.style.opacity = "0";
      }
      document.body.appendChild(ta);
      safeFocus(ta);
      ta.select();
      const ok = typeof document.execCommand === "function" ? document.execCommand("copy") : false;
      ta.remove();
      return ok;
    } catch (_e) {
      return false;
    }
  }

  /* ------------------------------------------------------------------
   * Sticky Topbar Offset & Saved Projects Sync (smoke_test R7#2 safe)
   * ------------------------------------------------------------------ */

  function syncSavedProjectsOffset() {
    const tb = els.topbar || (typeof document.querySelector === "function" ? document.querySelector(".topbar") : null);
    if (!tb) return;
    const h = Math.max(48, Math.round(tb.offsetHeight || (typeof tb.getBoundingClientRect === "function" ? tb.getBoundingClientRect().height : 62) || 62));
    if (document.documentElement && document.documentElement.style && typeof document.documentElement.style.setProperty === "function") {
      document.documentElement.style.setProperty("--topbar-h", `${h}px`);
    }
    if (els.savedProjectsStrip && els.savedProjectsStrip.style) {
      els.savedProjectsStrip.style.top = `${h}px`;
    }
  }

  function initTopbarResizeSync() {
    syncSavedProjectsOffset();
    const tb = els.topbar || (typeof document.querySelector === "function" ? document.querySelector(".topbar") : null);
    if (tb && typeof ResizeObserver === "function") {
      try {
        const ro = new ResizeObserver(() => syncSavedProjectsOffset());
        ro.observe(tb);
      } catch (_e) {
        // Ignore in minimal DOM mocks
      }
    }
    if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
      window.addEventListener("resize", syncSavedProjectsOffset);
    }
  }

  /* ------------------------------------------------------------------
   * Smoke-Test Preserved Helpers: clearOptimizedPrompt & updateQuickEditPills
   * ------------------------------------------------------------------ */

  function clearOptimizedPrompt() {
    state.optimizeSeq += 1;
    if (els.optimizedPromptText) els.optimizedPromptText.value = "";
    if (els.optimizedPromptBox) els.optimizedPromptBox.classList.add("hidden");
  }

  function updateQuickEditPills(spec) {
    const sp = spec || (state.currentProject && state.currentProject.spec) || state.draftSpec;
    const mode = sp.mode || "shadowbox_framed";
    const frame = sp.frame_shape || "none";
    const pack = sp.pack_theme || "Custom_72_Swatch";
    const layerCount = Number((state.currentProject && state.currentProject.layers) || sp.max_layers || 10);
    const hasFrame = mode !== "diecut_cake_topper" && mode !== "diecut_ornament" && frame !== "none";

    $$(".quick-pill").forEach((pill) => {
      const modesAttr = pill.dataset ? pill.dataset.modes : "";
      const modeOk = !modesAttr || modesAttr.split(",").map((s) => s.trim()).includes(mode);
      const requiresFrame = pill.dataset && pill.dataset.requiresFrame === "true";
      const frameOk = !requiresFrame || hasFrame;
      const minLayersRaw = pill.dataset ? pill.dataset.minLayers : "";
      const layersOk = !minLayersRaw || layerCount >= Number(minLayersRaw);
      const skipWhen = pill.dataset ? pill.dataset.skipWhen : "";
      let skipHit = false;
      if (skipWhen) {
        const [k, v] = skipWhen.split(":");
        if (k === "frame" && frame === v) skipHit = true;
        if (k === "pack" && pack === v) skipHit = true;
      }
      pill.classList.toggle("hidden", !(modeOk && frameOk && layersOk && !skipHit));
    });
  }

  /* ------------------------------------------------------------------
   * Controls Drawer <-> draftSpec Bidirectional Sync
   * ------------------------------------------------------------------ */

  /* ------------------------------------------------------------------
   * Progressive Control Disclosure, Layout & Two-Speed Apply Bar
   * ------------------------------------------------------------------ */

  function computeCheapestCheckpoint(dirtySet, proj = state.currentProject) {
    if (!dirtySet || !dirtySet.size) return "layers";
    const stage = inferProjectStage(proj);
    if (stage === "source") return "source";
    if (stage === "adapted") return "adapted";
    const base = state.committedSpec || (proj && proj.spec) || {};
    const cur = state.draftSpec || {};
    let rank = 0; // 0 = layers, 1 = adapted, 2 = source
    dirtySet.forEach((key) => {
      if (key === "mode" || key === "style_profile") {
        const cakeToOrn = key === "mode" && base.mode === "diecut_cake_topper" && cur.mode === "diecut_ornament";
        rank = Math.max(rank, cakeToOrn ? 1 : 2);
      } else if (key === "adaptation_fidelity") {
        if ((cur.adaptation_latitude || "balanced") !== (base.adaptation_latitude || "balanced")) {
          rank = Math.max(rank, 2);
        } else {
          rank = Math.max(rank, 1);
        }
      } else if (
        key === "size" ||
        key === "enable_pen_accents" ||
        key === "allow_multipiece_applique" ||
        key === "ergonomics" ||
        (key === "heirloom" && (cur.personal_inlay_motif || "none") !== (base.personal_inlay_motif || "none"))
      ) {
        rank = Math.max(rank, 1);
      } else if (key === "layer_count") {
        const oldL = Number(base.max_layers || 10);
        const newL = Number(cur.max_layers || 10);
        if (newL > oldL) rank = Math.max(rank, 1);
      }
    });
    return rank >= 2 ? "source" : rank === 1 ? "adapted" : "layers";
  }

  const VALID_PAPER_FINISHES = ["matte", "glitter", "shimmer", "metallic_foil", "vellum"];
  const FINISH_BADGE_LABELS = {
    matte: "Matte",
    glitter: "✦ Glitter",
    shimmer: "✧ Shimmer",
    metallic_foil: "◈ Foil",
    vellum: "◌ Vellum",
  };

  function normalizePaperFinish(raw) {
    const val = String(raw || "matte").trim().toLowerCase().replace(/[\s-]+/g, "_");
    if (val === "foil" || val === "metallic") return "metallic_foil";
    if (val === "sparkle" || val === "sparkling" || val === "pearlescent" || val === "pearl") return "shimmer";
    return VALID_PAPER_FINISHES.includes(val) ? val : "matte";
  }

  function normalizePaletteFinishesMap(raw) {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
    const out = {};
    Object.keys(raw).forEach((k) => {
      const hx = normalizeHex(k);
      if (hx) out[hx] = normalizePaperFinish(raw[k]);
    });
    return Object.keys(out).length ? out : null;
  }

  function createFinishBadge(finish, { clickable = false, title = "" } = {}) {
    const norm = normalizePaperFinish(finish);
    const el = document.createElement(clickable ? "button" : "span");
    if (clickable) el.type = "button";
    el.className = `finish-badge finish-badge--${norm}`;
    el.dataset.finish = norm;
    el.textContent = FINISH_BADGE_LABELS[norm] || "Matte";
    if (title) el.title = title;
    return el;
  }

  function recomputeDirtyControls(explicitKey = null) {
    if (!state.currentProject || !state.committedSpec) {
      if (explicitKey) state.dirtyControls.add(explicitKey);
      syncSidebarApplyBar();
      return;
    }
    const base = state.committedSpec;
    const cur = state.draftSpec;
    const nextDirty = new Set();

    const samePal = (a, b) => JSON.stringify(Array.isArray(a) ? a : null) === JSON.stringify(Array.isArray(b) ? b : null);
    const sameFinishes = (a, b) => JSON.stringify(normalizePaletteFinishesMap(a)) === JSON.stringify(normalizePaletteFinishesMap(b));
    if (Math.abs(Number(cur.w_mm || 127) - Number(base.w_mm || 127)) > 0.5 || Math.abs(Number(cur.h_mm || 177.8) - Number(base.h_mm || 177.8)) > 0.5) {
      nextDirty.add("size");
    }
    if ((cur.mode || "shadowbox_framed") !== (base.mode || "shadowbox_framed")) nextDirty.add("mode");
    if ((cur.style_profile || "classic") !== (base.style_profile || "classic")) nextDirty.add("style_profile");
    if ((cur.frame_shape || null) !== (base.frame_shape || null)) nextDirty.add("frame_shape");
    if ((cur.filigree_style || "none") !== (base.filigree_style || "none")) nextDirty.add("filigree_style");
    if (Number(cur.max_layers || 10) !== Number(base.max_layers || 10)) nextDirty.add("layer_count");
    if (
      (cur.pack_theme || "Custom_72_Swatch") !== (base.pack_theme || "Custom_72_Swatch") ||
      !samePal(cur.custom_palette, base.custom_palette) ||
      Boolean(cur.palette_locked) !== Boolean(base.palette_locked) ||
      !sameFinishes(cur.palette_finishes, base.palette_finishes)
    ) {
      nextDirty.add("palette");
    }
    if ((cur.custom_text || null) !== (base.custom_text || null)) nextDirty.add("custom_text");
    if ((cur.font_style || "auto") !== (base.font_style || "auto")) nextDirty.add("font_style");
    if ((cur.lettering_mode || "stencil_cutout") !== (base.lettering_mode || "stencil_cutout")) nextDirty.add("lettering_mode");
    if (Boolean(cur.enable_pen_accents) !== Boolean(base.enable_pen_accents)) nextDirty.add("enable_pen_accents");
    if (Boolean(cur.allow_multipiece_applique) !== Boolean(base.allow_multipiece_applique)) nextDirty.add("allow_multipiece_applique");
    if ((cur.adaptation_latitude || "balanced") !== (base.adaptation_latitude || "balanced") || (cur.converter_id || "") !== (base.converter_id || "")) {
      nextDirty.add("adaptation_fidelity");
    }
    if (
      (cur.ergonomic_preset || "standard") !== (base.ergonomic_preset || "standard") ||
      (cur.time_budget_min || null) !== (base.time_budget_min || null)
    ) {
      nextDirty.add("ergonomics");
    }
    if (
      (cur.personal_inlay_motif || "none") !== (base.personal_inlay_motif || "none") ||
      (cur.heirloom_dedication || null) !== (base.heirloom_dedication || null) ||
      Boolean(cur.heirloom_keepsake_pocket) !== Boolean(base.heirloom_keepsake_pocket)
    ) {
      nextDirty.add("heirloom");
    }

    state.dirtyControls = nextDirty;
    syncSidebarApplyBar();
  }

  function syncSidebarApplyBar() {
    if (!els.sidebarApplyBar) return;
    const hasProj = Boolean(state.currentProject);
    const cnt = state.dirtyControls.size;
    const showBar = hasProj && cnt > 0;
    els.sidebarApplyBar.classList.toggle("hidden", !showBar);
    if (!showBar) return;

    const ckpt = computeCheapestCheckpoint(state.dirtyControls, state.currentProject);
    const labels = Array.from(state.dirtyControls).map((k) => (CONTROL_REGISTRY[k] ? CONTROL_REGISTRY[k].label : k));
    if (els.sidebarApplySummary) {
      els.sidebarApplySummary.textContent = `${cnt} pending edit${cnt === 1 ? "" : "s"} (${labels.slice(0, 2).join(", ")}${cnt > 2 ? "…" : ""})`;
    }
    if (els.sidebarApplyBtn) {
      const stage = inferProjectStage(state.currentProject);
      els.sidebarApplyBtn.textContent =
        stage === "built"
          ? `Apply Changes (Resume from ${ckpt})`
          : stage === "adapted"
            ? "Apply Changes (Re-adapt Plan)"
            : "Apply Changes (Update Concept)";
      els.sidebarApplyBtn.disabled = Boolean(state.busy);
    }
  }

  function syncWorkspaceLayout() {
    const isMinimal =
      !IS_MCP_APP_HOST &&
      !state.lightTablePeekOpen &&
      state.chatHistory.length === 0 &&
      !state.currentProject &&
      !state.showAllControls &&
      state.revealedControls.size === 0 &&
      !state.sidebarOpen;
    const sidebarVisible =
      !isMinimal && (state.showAllControls || state.sidebarOpen);
    const stageVisible = true;

    if (els.atelierMain) {
      els.atelierMain.classList.toggle("atelier-main--minimal", isMinimal);
      els.atelierMain.classList.toggle("atelier-main--active", !isMinimal);
      els.atelierMain.classList.toggle("atelier-main--no-sidebar", !sidebarVisible);
      els.atelierMain.classList.toggle("atelier-main--no-stage", !stageVisible);
    }
    if (els.stagePane) els.stagePane.classList.toggle("hidden", !stageVisible);
    if (els.chatBriefStrip) els.chatBriefStrip.classList.toggle("hidden", isMinimal);
    if (els.starterInspirationRow) els.starterInspirationRow.classList.toggle("hidden", !isMinimal);
  }

  function syncEmergentSidebar() {
    const count = state.revealedControls.size;
    if (els.revealedControlsCount) {
      els.revealedControlsCount.textContent = String(count);
      els.revealedControlsCount.classList.toggle("hidden", count === 0);
    }
    $$(".emergent-control-card[data-control-key]").forEach((card) => {
      const key = card.dataset && card.dataset.controlKey;
      const visible = state.showAllControls || (key && state.revealedControls.has(key));
      card.classList.toggle("hidden", !visible);
      card.classList.toggle("control-just-added", Boolean(key && state.justAddedControls.has(key)));
    });
    if (els.sidebarAdvancedSection) {
      els.sidebarAdvancedSection.classList.toggle("hidden", !state.showAllControls);
    }
    if (els.toggleShowAllControlsBtn) {
      els.toggleShowAllControlsBtn.textContent = state.showAllControls ? "Show only active controls" : "Show all controls";
    }
    if (els.sidebarControlsSubtitle) {
      els.sidebarControlsSubtitle.textContent = state.showAllControls
        ? "All 15 VibeCut parameters unlocked."
        : count > 0
          ? `${count} active parameter${count === 1 ? "" : "s"} revealed.`
          : "Emergent 1:1 die-cut tolerances.";
    }
    const shouldShowSidebar = state.showAllControls || state.sidebarOpen;
    if (els.controlsDrawer) {
      els.controlsDrawer.classList.toggle("hidden", !shouldShowSidebar);
      els.controlsDrawer.setAttribute("aria-hidden", shouldShowSidebar ? "false" : "true");
    }
    if (els.controlsBackdrop) {
      els.controlsBackdrop.classList.toggle("hidden", !shouldShowSidebar);
    }
    if (els.toggleControlsBtn) {
      els.toggleControlsBtn.setAttribute("aria-expanded", shouldShowSidebar ? "true" : "false");
    }
    syncSidebarApplyBar();
    syncWorkspaceLayout();
  }

  function isWideDesktopViewport() {
    return typeof window === "undefined" || !window.innerWidth || window.innerWidth > 1100;
  }

  function revealControls(keys, { openSidebar = true } = {}) {
    if (!Array.isArray(keys) || !keys.length) {
      syncEmergentSidebar();
      return;
    }
    const freezeAnim =
      typeof document !== "undefined" &&
      typeof document.getElementById === "function" &&
      Boolean(document.getElementById("__cs_freeze_css"));
    const newlyAdded = [];
    keys.forEach((rawKey) => {
      const k = String(rawKey || "").trim();
      if (!CONTROL_REGISTRY[k]) return;
      if (!state.revealedControls.has(k)) {
        state.revealedControls.add(k);
        if (!freezeAnim) {
          state.justAddedControls.add(k);
        }
        newlyAdded.push(k);
      }
    });
    if (newlyAdded.length && openSidebar && isWideDesktopViewport()) {
      state.sidebarOpen = true;
    }
    syncEmergentSidebar();
    if (newlyAdded.length && !freezeAnim) {
      setTimeout(() => {
        newlyAdded.forEach((k) => state.justAddedControls.delete(k));
        $$(".emergent-control-card[data-control-key]").forEach((card) => {
          if (card.dataset && !state.justAddedControls.has(card.dataset.controlKey)) {
            card.classList.remove("control-just-added");
          }
        });
      }, 1500);
    }
  }

  function renderHeroObjectsBar(proj = state.currentProject, heroes = state.heroObjects) {
    if (!els.stageHeroObjectsBar) return;
    const list = Array.isArray(heroes) ? heroes.filter(Boolean) : [];
    const stage = inferProjectStage(proj);
    const showBar = Boolean(proj) && (list.length > 0 || stage === "source" || stage === "adapted");
    els.stageHeroObjectsBar.classList.toggle("hidden", !showBar);
    if (!showBar) return;

    if (els.stageHeroObjectsList) {
      els.stageHeroObjectsList.innerHTML = "";
      const items = list.length ? list : ["Primary Subject"];
      items.forEach((h) => {
        const pill = document.createElement("span");
        pill.className = "hero-obj-pill";
        pill.textContent = `✓ ${h}`;
        els.stageHeroObjectsList.appendChild(pill);
      });
    }
    if (els.stageBuildCutBtn) {
      const canBuild = stage === "source" || stage === "adapted";
      els.stageBuildCutBtn.classList.toggle("hidden", !canBuild);
      els.stageBuildCutBtn.disabled = Boolean(state.busy);
    }
  }

  function handleSidebarReset() {
    if (!state.committedSpec) return;
    state.draftSpec = { ...state.committedSpec };
    state.dirtyControls.clear();
    syncControlsFromDraftSpec(state.draftSpec);
    syncSidebarApplyBar();
    showToast("Reverted pending sidebar changes.");
  }

  async function handleSidebarApplyChanges() {
    const proj = state.currentProject;
    if (!proj || !proj.project_id || !state.dirtyControls.size || state.busy) return;
    const sp = readDraftSpecFromControls();
    const stage = inferProjectStage(proj);
    const ckpt = computeCheapestCheckpoint(state.dirtyControls, proj);

    if (stage !== "built") {
      await executeAssistantTool(
        stage === "adapted" ? "adapt_to_cardstock_plan" : "generate_concept_mockup",
        {
          stage: stage === "adapted" ? "adapted" : "source",
          force_regenerate: stage === "source",
          iterative_notes: "Apply updated sidebar parameters",
        },
        "Apply sidebar changes"
      );
      return;
    }

    if (els.toast) els.toast.classList.add("hidden");
    setBusy(true, `Applying sidebar edits (Resume from ${ckpt})…`, formatBriefLine(sp));
    const seq = ++state.requestSeq;
    const apiKey = (els.geminiKeyInput && els.geminiKeyInput.value.trim()) || undefined;
    const payload = {
      resume_from: ckpt,
      iterative_notes: "",
      spec_updates: {
        frame_shape: sp.frame_shape || "none",
        filigree_style: sp.filigree_style,
        pack_theme: sp.pack_theme,
        max_layers: sp.max_layers,
        custom_text: sp.custom_text,
        custom_palette: sp.custom_palette,
        palette_locked: Boolean(sp.palette_locked),
        palette_finishes: normalizePaletteFinishesMap(sp.palette_finishes),
        style_profile: sp.style_profile || "classic",
        zone_foam_mm: Number(sp.zone_foam_mm || 0.8),
        font_style: sp.font_style || "auto",
        lettering_mode: sp.allow_multipiece_applique ? (sp.lettering_mode || "stencil_cutout") : "stencil_cutout",
        ergonomic_preset: sp.ergonomic_preset || "standard",
        time_budget_min: sp.time_budget_min != null ? Number(sp.time_budget_min) : null,
        heirloom_dedication: sp.heirloom_dedication || null,
        heirloom_keepsake_pocket: Boolean(sp.heirloom_keepsake_pocket),
        personal_inlay_motif: sp.personal_inlay_motif || "none",
        converter_id: sp.converter_id,
        mode: sp.mode,
        adaptation_latitude: sp.adaptation_latitude,
        allow_multipiece_applique: sp.allow_multipiece_applique,
        enable_pen_accents: sp.enable_pen_accents,
        use_semantic_adaptation: sp.use_semantic_adaptation,
        w_mm: sp.w_mm,
        h_mm: sp.h_mm,
      },
      swarm_personas: sp.swarm_personas,
      medium_autonomy: sp.medium_autonomy,
      enable_pen_accents: sp.enable_pen_accents,
      max_orchestration_rounds: sp.max_orchestration_rounds,
    };
    if (apiKey) payload.api_key = apiKey;

    try {
      const done = await streamSseRequest(
        `/api/projects/${encodeURIComponent(proj.project_id)}/resume/stream`,
        { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) },
        { onEvent: handleStreamActivityEvent }
      );
      if (seq !== state.requestSeq) return;
      setBusy(false);
      const bundle = done.bundle || done.project || done;
      renderProject(bundle, { autoFocusStage: "preview_25d" });
      const sevCnt = getSevereDefects(bundle).length;
      appendStageMockupCard("built", bundle, {
        summary: sevCnt
          ? `Applied sidebar edits (resumed from **${ckpt}**), but **${sevCnt} severe defect(s)** block cutting.`
          : `Applied sidebar edits (resumed from **${ckpt}**) — certified **${bundle.qa_score}**.`,
      });
      loadProjects();
    } catch (err) {
      if (seq !== state.requestSeq) return;
      setBusy(false);
      if (err && err.payload && Array.isArray(err.payload.severe_defects) && err.payload.severe_defects.length) {
        const failedBundle = err.payload.bundle || err.payload.project;
        if (failedBundle) {
          failedBundle.severe_defects = err.payload.severe_defects;
          failedBundle.ready_to_cut = false;
          renderProject(failedBundle, { autoFocusStage: "preview_25d" });
        } else {
          renderSevereBlockerBanner(err.payload.severe_defects);
        }
      }
      showToast(err.message || "Failed applying sidebar changes.", "error");
    }
  }

  function openControlsDrawer(open) {
    const isOpen = Boolean(open);
    state.sidebarOpen = isOpen;
    state.sidebarPinnedManual = isOpen;
    if (!isOpen) {
      state.showAllControls = false;
    } else if (state.revealedControls.size === 0 && !state.showAllControls) {
      state.showAllControls = true;
    }
    syncEmergentSidebar();
  }

  if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
    window.addEventListener("resize", () => {
      if (!isWideDesktopViewport() && state.sidebarOpen && !state.sidebarPinnedManual && !state.showAllControls) {
        state.sidebarOpen = false;
        syncEmergentSidebar();
      } else if (isWideDesktopViewport() && !state.sidebarOpen && state.revealedControls.size > 0 && !state.sidebarPinnedManual) {
        state.sidebarOpen = true;
        syncEmergentSidebar();
      }
    });
  }

  function syncSizeSelectForSpec(wMm, hMm) {
    if (!els.sizeSelect) return;
    const preset = sizePresetFromDims(wMm, hMm);
    const opts = Array.from(els.sizeSelect.options || []);
    let customOpt = opts.find((o) => o.value === "custom");
    if (preset === "custom") {
      if (!customOpt) {
        customOpt = document.createElement("option");
        customOpt.value = "custom";
        els.sizeSelect.appendChild(customOpt);
      }
      customOpt.textContent = `Custom (${Math.round(wMm)}×${Math.round(hMm)} mm)`;
      els.sizeSelect.value = "custom";
    } else {
      if (customOpt && typeof customOpt.remove === "function") customOpt.remove();
      els.sizeSelect.value = preset;
    }
  }

  function syncSegmentedGroup(selector, attrName, value) {
    const valStr = String(value);
    $$(selector).forEach((btn) => {
      const match = btn.dataset && String(btn.dataset[attrName]) === valStr;
      btn.classList.toggle("active", match);
      btn.setAttribute("aria-checked", match ? "true" : "false");
    });
  }

  function syncSwarmPersonaPills(level) {
    const n = Math.max(1, Math.min(4, Number(level || 3)));
    if (els.swarmPersonasValue) els.swarmPersonasValue.textContent = `${n} Persona${n === 1 ? "" : "s"}`;
    $$(".swarm-persona-pill").forEach((pill) => {
      const lvl = Number((pill.dataset && pill.dataset.personaLevel) || 1);
      pill.classList.toggle("active", lvl <= n);
    });
  }

  function syncControlsFromDraftSpec(spec = state.draftSpec) {
    if (!spec) return;
    if (els.promptInput && typeof spec.prompt === "string") els.promptInput.value = spec.prompt;
    if (els.modeSelect && spec.mode) els.modeSelect.value = spec.mode;
    syncSizeSelectForSpec(spec.w_mm || 127.0, spec.h_mm || 177.8);
    if (els.frameSelect) els.frameSelect.value = spec.frame_shape || "none";
    if (els.filigreeSelect) els.filigreeSelect.value = spec.filigree_style || "none";
    if (els.packSelect) els.packSelect.value = spec.pack_theme || "Custom_72_Swatch";
    if (els.layersSlider) els.layersSlider.value = String(spec.max_layers || 10);
    if (els.layersValue) els.layersValue.textContent = `${spec.max_layers || 10} layers`;
    if (els.bannerTextInput) els.bannerTextInput.value = spec.custom_text || "";
    if (els.converterSelect && spec.converter_id) {
      state.preferredConverterId = spec.converter_id;
      const hasOpt = Array.from(els.converterSelect.options || []).some((o) => o.value === spec.converter_id);
      if (!hasOpt) {
        const opt = document.createElement("option");
        opt.value = spec.converter_id;
        opt.textContent = spec.converter_id;
        els.converterSelect.appendChild(opt);
      }
      els.converterSelect.value = spec.converter_id;
    }
    syncSegmentedGroup("[data-adaptation-latitude]", "adaptationLatitude", spec.adaptation_latitude || "balanced");
    syncSegmentedGroup("[data-allow-multipiece]", "allowMultipiece", Boolean(spec.allow_multipiece_applique));
    syncSegmentedGroup("[data-style-profile]", "styleProfile", spec.style_profile || "classic");
    if (els.fontStyleSelect) els.fontStyleSelect.value = spec.font_style || "auto";
    const mpEnabled = Boolean(spec.allow_multipiece_applique);
    const effLet = mpEnabled ? (spec.lettering_mode || "stencil_cutout") : "stencil_cutout";
    state.draftSpec.lettering_mode = effLet;
    syncSegmentedGroup("[data-lettering-mode]", "letteringMode", effLet);
    syncLetteringModeAvailability(mpEnabled);
    if (els.swarmPersonasSlider) els.swarmPersonasSlider.value = String(spec.swarm_personas || 3);
    syncSwarmPersonaPills(spec.swarm_personas || 3);
    if (els.mediumAutonomyToggle) els.mediumAutonomyToggle.checked = spec.medium_autonomy !== false;
    if (els.enablePenAccentsToggle) els.enablePenAccentsToggle.checked = Boolean(spec.enable_pen_accents);
    if (els.orchestrationRoundsSelect) els.orchestrationRoundsSelect.value = String(spec.max_orchestration_rounds || 3);
    state.customPalette = Array.isArray(spec.custom_palette) ? [...spec.custom_palette] : [];
    state.draftSpec.palette_locked = Boolean(spec.palette_locked && state.customPalette.length >= 2);
    state.draftSpec.palette_finishes = normalizePaletteFinishesMap(spec.palette_finishes);
    renderCustomPaletteChips();
    updateBriefSummaryAndLightTable();
    updateQuickEditPills(spec);
  }

  function readDraftSpecFromControls() {
    const preset = (els.sizeSelect && els.sizeSelect.value) || state.draftSpec.size_preset || "5x7";
    const dims = SIZE_PRESETS[preset] || { w: state.draftSpec.w_mm || 127.0, h: state.draftSpec.h_mm || 177.8 };
    const conv = (els.converterSelect && els.converterSelect.value) || state.draftSpec.converter_id || "semantic_adaptation";
    const next = {
      ...state.draftSpec,
      prompt: (els.promptInput ? els.promptInput.value : state.draftSpec.prompt) || "",
      mode: (els.modeSelect && els.modeSelect.value) || "shadowbox_framed",
      size_preset: preset,
      w_mm: dims.w,
      h_mm: dims.h,
      frame_shape: els.frameSelect && els.frameSelect.value !== "none" ? els.frameSelect.value : null,
      filigree_style: (els.filigreeSelect && els.filigreeSelect.value) || "none",
      pack_theme: (els.packSelect && els.packSelect.value) || "Custom_72_Swatch",
      max_layers: Number((els.layersSlider && els.layersSlider.value) || 10),
      custom_text: (els.bannerTextInput && els.bannerTextInput.value.trim()) || null,
      converter_id: conv,
      use_semantic_adaptation: conv === "semantic_adaptation",
      custom_palette: state.customPalette.length >= 2 ? [...state.customPalette] : null,
      palette_locked: Boolean(state.draftSpec.palette_locked && state.customPalette.length >= 2),
      palette_finishes: normalizePaletteFinishesMap(state.draftSpec.palette_finishes),
      font_style: (els.fontStyleSelect && els.fontStyleSelect.value) || state.draftSpec.font_style || "auto",
      lettering_mode: state.draftSpec.allow_multipiece_applique ? (state.draftSpec.lettering_mode || "stencil_cutout") : "stencil_cutout",
      swarm_personas: Number((els.swarmPersonasSlider && els.swarmPersonasSlider.value) || 3),
      medium_autonomy: els.mediumAutonomyToggle ? Boolean(els.mediumAutonomyToggle.checked) : true,
      enable_pen_accents: els.enablePenAccentsToggle ? Boolean(els.enablePenAccentsToggle.checked) : false,
      max_orchestration_rounds: Number((els.orchestrationRoundsSelect && els.orchestrationRoundsSelect.value) || 3),
    };
    state.draftSpec = next;
    updateBriefSummaryAndLightTable();
    updateQuickEditPills(next);
    return next;
  }

  /* ------------------------------------------------------------------
   * Live Light-Table SVG Paper-Frame Spec Preview (Before Sketching)
   * ------------------------------------------------------------------ */

  function syncLetteringModeAvailability(mpEnabled) {
    $$("[data-lettering-mode='applique_letters']").forEach((btn) => {
      btn.disabled = !mpEnabled;
      btn.setAttribute("aria-disabled", mpEnabled ? "false" : "true");
      btn.title = mpEnabled ? "Loose unbridged cut letters with glue guide" : "Requires Multi-Piece Appliqué topology";
    });
    if (els.letteringModeNotice) {
      els.letteringModeNotice.classList.toggle("hidden", Boolean(mpEnabled));
    }
  }

  function updateBriefSummaryAndLightTable() {
    if (els.composerBriefSummary) {
      els.composerBriefSummary.textContent = formatBriefLine(state.draftSpec);
    }
    if (!state.currentProject) {
      renderLivePaperSpecPreview(state.draftSpec);
    }
    if (instruments && typeof instruments.onDraftSpecUpdated === "function") {
      instruments.onDraftSpecUpdated(state.draftSpec);
    }
  }

  function renderLivePaperSpecPreview(spec) {
    if (!els.liveFrameSvgWrap) return;
    const sp = (spec && typeof spec === "object" ? spec : state.draftSpec) || defaultDraftSpec();
    const wMm = finiteNum(sp.w_mm, 127.0, 20.0, 400.0);
    const hMm = finiteNum(sp.h_mm, 177.8, 20.0, 400.0);
    const ratio = wMm / Math.max(hMm, 1);
    const svgW = ratio >= 1 ? 200 : Math.round(220 * ratio);
    const svgH = ratio >= 1 ? Math.round(200 / ratio) : 220;
    const frame = safeStr(sp.frame_shape || "none");
    const rawSwatches =
      Array.isArray(sp.custom_palette) && sp.custom_palette.length >= 2
        ? sp.custom_palette
        : PACK_PREVIEW_SWATCHES[sp.pack_theme] || PACK_PREVIEW_SWATCHES.Custom_72_Swatch;
    const swatches = rawSwatches.map((hx, idx) => normalizeHex(hx) || PACK_PREVIEW_SWATCHES.Custom_72_Swatch[idx % 6]);
    const bgHex = swatches[swatches.length - 1] || "#1B2A4A";
    const midHex = swatches[0] || "#1B432C";
    const accHex = swatches[1] || "#C8232C";
    const frameHex = swatches[2] || "#F6F1E3";

    let aperturePath = "";
    const m = 18;
    const iw = svgW - m * 2;
    const ih = svgH - m * 2;
    if (frame === "oval") {
      aperturePath = `<ellipse cx="${svgW / 2}" cy="${svgH / 2}" rx="${iw * 0.45}" ry="${ih * 0.45}" fill="black" />`;
    } else if (frame === "arch") {
      const r = iw * 0.46;
      const topY = m + r;
      aperturePath = `<path d="M ${svgW / 2 - r} ${svgH - m} L ${svgW / 2 - r} ${topY} A ${r} ${r} 0 0 1 ${svgW / 2 + r} ${topY} L ${svgW / 2 + r} ${svgH - m} Z" fill="black" />`;
    } else if (frame === "scalloped") {
      aperturePath = `<rect x="${m + 4}" y="${m + 4}" width="${iw - 8}" height="${ih - 8}" rx="18" fill="black" />`;
    }

    const maskSvg =
      frame !== "none"
        ? `<defs><mask id="atelier-ap"><rect width="${svgW}" height="${svgH}" fill="white"/>${aperturePath}</mask></defs>`
        : "";
    const matLayer =
      frame !== "none"
        ? `<rect width="${svgW}" height="${svgH}" rx="7" fill="${frameHex}" mask="url(#atelier-ap)" stroke="var(--paper-border-strong)" stroke-width="1.2"/>`
        : "";
    const textBadge = sp.custom_text
      ? `<g><rect x="${svgW * 0.14}" y="${svgH - 28}" width="${svgW * 0.72}" height="18" rx="4" fill="var(--paper-surface)" stroke="var(--paper-border-strong)"/><text x="${svgW / 2}" y="${svgH - 16}" text-anchor="middle" font-size="8.5" font-weight="700" fill="var(--ink-primary)">${escapeHtml(sp.custom_text.slice(0, 22))}</text></g>`
      : "";

    els.liveFrameSvgWrap.innerHTML = `
      <svg width="${svgW}" height="${svgH}" viewBox="0 0 ${svgW} ${svgH}" role="img" aria-label="Paper craft aspect and frame preview" style="filter: drop-shadow(0 8px 18px var(--svg-shadow));">
        ${maskSvg}
        <rect width="${svgW}" height="${svgH}" rx="7" fill="${bgHex}" />
        <circle cx="${svgW * 0.5}" cy="${svgH * 0.34}" r="${Math.min(svgW, svgH) * 0.2}" fill="${frameHex}" opacity="0.88" />
        <path d="M 0 ${svgH * 0.68} Q ${svgW * 0.35} ${svgH * 0.52} ${svgW * 0.65} ${svgH * 0.62} T ${svgW} ${svgH * 0.58} L ${svgW} ${svgH} L 0 ${svgH} Z" fill="${midHex}" />
        <path d="M ${svgW * 0.25} ${svgH * 0.85} L ${svgW * 0.5} ${svgH * 0.42} L ${svgW * 0.75} ${svgH * 0.85} Z" fill="${accHex}" opacity="0.92" />
        ${matLayer}
        ${textBadge}
      </svg>
    `;

    if (els.draftPromptPreview) {
      els.draftPromptPreview.textContent = sp.prompt && sp.prompt.trim()
        ? `“${sp.prompt.trim().slice(0, 62)}${sp.prompt.trim().length > 62 ? "…" : ""}”`
        : `${wMm.toFixed(1)} × ${hMm.toFixed(1)} MM · 216 GSM COLORPLAN · DRAG TO TILT`;
    }

    if (els.draftSpecPills) {
      els.draftSpecPills.innerHTML = "";
      const preset = sp.size_preset || sizePresetFromDims(wMm, hMm);
      const chips = [
        SIZE_PRESETS[preset] ? SIZE_PRESETS[preset].label : `${Math.round(wMm)}×${Math.round(hMm)} mm`,
        frame !== "none" ? `${frame[0].toUpperCase()}${frame.slice(1)} Frame` : "Frameless",
        `${sp.max_layers || 10} Layers`,
        sp.enable_pen_accents ? "Joy Pen Accents" : "Cut-Only",
      ];
      if (sp.custom_text) chips.push(`Plaque: "${sp.custom_text}"`);
      chips.forEach((c) => {
        const span = document.createElement("span");
        span.className = "spec-chip";
        span.textContent = c;
        els.draftSpecPills.appendChild(span);
      });
    }

    if (els.draftSwatchFan) {
      els.draftSwatchFan.innerHTML = "";
      swatches.slice(0, 8).forEach((hx) => {
        const chip = document.createElement("span");
        chip.className = "fan-chip";
        const dot = document.createElement("i");
        if (dot.style) dot.style.background = hx;
        const lbl = document.createElement("span");
        lbl.textContent = swatchName(hx);
        chip.appendChild(dot);
        chip.appendChild(lbl);
        els.draftSwatchFan.appendChild(chip);
      });
    }
  }

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  /* ------------------------------------------------------------------
   * Custom 72-Swatch Palette Builder (in Studio Controls)
   * ------------------------------------------------------------------ */

  function renderCustomPaletteChips() {
    if (!els.customPaletteChips) return;
    els.customPaletteChips.innerHTML = "";
    const finishes = normalizePaletteFinishesMap(state.draftSpec.palette_finishes) || {};
    const isLocked = Boolean(state.draftSpec.palette_locked && state.customPalette.length >= 2);
    const hasFinishes = Object.keys(finishes).length > 0 || isLocked;

    if (els.paletteLockedPill) {
      els.paletteLockedPill.classList.toggle("hidden", !isLocked);
    }

    state.customPalette.forEach((rawHx) => {
      const hx = normalizeHex(rawHx) || rawHx;
      const fin = normalizePaperFinish(finishes[hx] || "matte");
      const chip = document.createElement("span");
      chip.className = "palette-chip";
      const dot = document.createElement("i");
      if (dot.style) dot.style.background = hx;
      if (fin !== "matte") dot.classList.add(`swatch-chip-dot--${fin}`);
      const txt = document.createElement("span");
      txt.textContent = swatchName(hx);

      chip.appendChild(dot);
      chip.appendChild(txt);

      if (hasFinishes || state.customPalette.length >= 2) {
        const finBadge = createFinishBadge(fin, {
          clickable: true,
          title: "Click to cycle paper finish (Matte → Glitter → Shimmer → Foil → Vellum)",
        });
        finBadge.addEventListener("click", () => {
          const curIdx = VALID_PAPER_FINISHES.indexOf(fin);
          const nextFin = VALID_PAPER_FINISHES[(curIdx + 1) % VALID_PAPER_FINISHES.length];
          const nextMap = { ...(normalizePaletteFinishesMap(state.draftSpec.palette_finishes) || {}), [hx]: nextFin };
          state.draftSpec.palette_finishes = nextMap;
          clearOptimizedPrompt();
          renderCustomPaletteChips();
          updateBriefSummaryAndLightTable();
          recomputeDirtyControls("palette");
        });
        chip.appendChild(finBadge);
      }

      const rm = document.createElement("button");
      rm.type = "button";
      rm.className = "palette-chip-remove";
      rm.textContent = "×";
      rm.setAttribute("aria-label", `Remove ${hx}`);
      rm.addEventListener("click", () => {
        state.customPalette = state.customPalette.filter((c) => c !== rawHx);
        state.draftSpec.custom_palette = state.customPalette.length >= 2 ? [...state.customPalette] : null;
        if (state.draftSpec.palette_finishes && state.draftSpec.palette_finishes[hx]) {
          const nextFin = { ...state.draftSpec.palette_finishes };
          delete nextFin[hx];
          state.draftSpec.palette_finishes = Object.keys(nextFin).length ? nextFin : null;
        }
        if (state.customPalette.length < 2) {
          state.draftSpec.palette_locked = false;
        }
        clearOptimizedPrompt();
        renderCustomPaletteChips();
        renderSwatchCatalogGrid();
        updateBriefSummaryAndLightTable();
        recomputeDirtyControls("palette");
      });
      chip.appendChild(rm);
      els.customPaletteChips.appendChild(chip);
    });
    if (els.clearCustomPaletteBtn) {
      els.clearCustomPaletteBtn.classList.toggle("hidden", state.customPalette.length === 0);
    }
    if (els.customPaletteHint) {
      els.customPaletteHint.textContent =
        state.customPalette.length === 1
          ? "Add at least 1 more color (custom palettes require 2–16 colors)."
          : isLocked
            ? `Strict lock active (${state.customPalette.length} colors) — click a finish badge to change paper stock.`
            : state.customPalette.length >= 2
              ? `${state.customPalette.length} custom cardstock swatches active.`
              : "Optional: lock 2–16 exact swatches from the 72-color library.";
    }
  }

  function addCustomPaletteColor(rawHex) {
    const hx = normalizeHex(rawHex);
    if (!hx) {
      showToast("Enter a valid #RRGGBB hex color.", "error");
      return;
    }
    if (state.customPalette.includes(hx)) return;
    if (state.customPalette.length >= 16) {
      showToast("Custom palette supports up to 16 swatches.", "error");
      return;
    }
    state.customPalette.push(hx);
    state.draftSpec.custom_palette = state.customPalette.length >= 2 ? [...state.customPalette] : null;
    clearOptimizedPrompt();
    renderCustomPaletteChips();
    renderSwatchCatalogGrid();
    updateBriefSummaryAndLightTable();
    recomputeDirtyControls("palette");
  }

  function renderSwatchCatalogGrid() {
    if (!els.swatchCatalogGrid) return;
    const q = ((els.swatchSearchInput && els.swatchSearchInput.value) || "").trim().toLowerCase();
    els.swatchCatalogGrid.innerHTML = "";
    state.swatchCatalog
      .filter((s) => !q || s.name.toLowerCase().includes(q) || s.hex.toLowerCase().includes(q) || (s.group || "").toLowerCase().includes(q))
      .forEach((s) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `catalog-swatch-btn${state.customPalette.includes(s.hex) ? " selected" : ""}`;
        if (btn.style) btn.style.background = s.hex;
        btn.title = `${s.name} (${s.hex})`;
        btn.setAttribute("aria-label", `${s.name} ${s.hex}`);
        btn.addEventListener("click", () => {
          if (state.customPalette.includes(s.hex)) {
            state.customPalette = state.customPalette.filter((c) => c !== s.hex);
            state.draftSpec.custom_palette = state.customPalette.length >= 2 ? [...state.customPalette] : null;
            clearOptimizedPrompt();
            renderCustomPaletteChips();
            renderSwatchCatalogGrid();
            updateBriefSummaryAndLightTable();
            recomputeDirtyControls("palette");
          } else {
            addCustomPaletteColor(s.hex);
          }
        });
        els.swatchCatalogGrid.appendChild(btn);
      });
  }

  /* ------------------------------------------------------------------
   * Severe Craft Defect Helpers & Blocker UI
   * ------------------------------------------------------------------ */

  const CRICUT_SEND_BLOCKED_TOOLTIP = "Blocked by severe hero/typography defects — fix before cutting";
  const CRICUT_SEND_DEFAULT_TOOLTIP = "Upload SVG and select material in Cricut Design Space (stops before physical Go)";

  function normalizeSevereDefect(raw) {
    if (!raw) return null;
    if (typeof raw === "string" && raw.trim()) {
      return { code: "SEVERE_DEFECT", category: "hero_object", target: "craft", message: raw.trim(), severity: "SEVERE" };
    }
    if (typeof raw !== "object" || Array.isArray(raw)) return null;
    const message = safeStr(raw.message || raw.detail || raw.code).trim();
    if (!message) return null;
    return {
      code: safeStr(raw.code, "SEVERE_DEFECT").trim() || "SEVERE_DEFECT",
      category: safeStr(raw.category, "hero_object").trim() || "hero_object",
      target: safeStr(raw.target, "craft").trim() || "craft",
      message,
      severity: safeStr(raw.severity, "SEVERE").trim().toUpperCase() || "SEVERE",
      layer_idx: raw.layer_idx != null ? raw.layer_idx : null,
      measured: raw.measured != null ? raw.measured : null,
      threshold: raw.threshold != null ? raw.threshold : null,
    };
  }

  function getSevereDefects(obj, readiness = null) {
    const src =
      readiness && Array.isArray(readiness.severe_defects)
        ? readiness.severe_defects
        : obj && Array.isArray(obj.severe_defects)
          ? obj.severe_defects
          : [];
    return src.map(normalizeSevereDefect).filter(Boolean);
  }

  function getActiveSevereDefects(proj = state.currentProject) {
    if (!proj || !proj.project_id) return [];
    const cached = state.readinessCache[readinessCacheKey(proj.project_id, proj.version || 1)] || null;
    return getSevereDefects(proj, cached);
  }

  function buildSevereDefectRowEl(defect, itemClass = "severe-blocker-item") {
    const li = document.createElement("li");
    li.className = itemClass;
    const codeEl = document.createElement("span");
    codeEl.className = "severe-code-pill";
    codeEl.textContent = `[${defect.code}]`;
    const targetEl = document.createElement("span");
    targetEl.className = "severe-defect-target";
    targetEl.textContent = defect.target;
    const msgEl = document.createElement("span");
    msgEl.className = "severe-defect-msg";
    msgEl.textContent = `— ${defect.message}`;
    li.appendChild(codeEl);
    li.appendChild(targetEl);
    li.appendChild(msgEl);
    return li;
  }

  function buildChatSevereAlertEl(defects, { maxItems = 4 } = {}) {
    const box = document.createElement("div");
    box.className = "chat-severe-alert";
    box.setAttribute("role", "alert");

    const head = document.createElement("div");
    head.className = "chat-severe-alert-head";
    head.textContent = `Blocked from Cut · ${defects.length} Severe Defect${defects.length === 1 ? "" : "s"}`;
    box.appendChild(head);

    const list = document.createElement("ul");
    list.className = "chat-severe-alert-list";
    defects.slice(0, maxItems).forEach((d) => {
      list.appendChild(buildSevereDefectRowEl(d, "chat-severe-alert-item"));
    });
    box.appendChild(list);

    if (defects.length > maxItems) {
      const more = document.createElement("div");
      more.className = "chat-severe-alert-more";
      more.textContent = `+${defects.length - maxItems} more severe defect${defects.length - maxItems === 1 ? "" : "s"} listed in the workbench banner above.`;
      box.appendChild(more);
    }
    return box;
  }

  function renderSevereBlockerBanner(defects) {
    if (!els.severeBlockerBanner) return;
    const list = Array.isArray(defects) ? defects.map(normalizeSevereDefect).filter(Boolean) : [];
    if (!list.length) {
      els.severeBlockerBanner.classList.add("hidden");
      if (els.severeBlockerCount) els.severeBlockerCount.textContent = "0";
      if (els.severeBlockerList) els.severeBlockerList.innerHTML = "";
      return;
    }
    els.severeBlockerBanner.classList.remove("hidden");
    if (els.severeBlockerCount) els.severeBlockerCount.textContent = String(list.length);
    if (els.severeBlockerList) {
      els.severeBlockerList.innerHTML = "";
      list.forEach((d) => {
        els.severeBlockerList.appendChild(buildSevereDefectRowEl(d, "severe-blocker-item"));
      });
    }
    if (els.btnAutofixSevere) {
      els.btnAutofixSevere.disabled = Boolean(state.busy || !state.currentProject);
    }
  }

  function syncSevereBlockerUi(proj = state.currentProject, readiness = null) {
    const defects = getSevereDefects(proj, readiness);
    const blocked = defects.length > 0;
    const stage = inferProjectStage(proj);
    const files = (proj && proj.files) || {};
    const hasSvg = Boolean(files.cricut_svg);
    const readyFlag =
      readiness && typeof readiness.ready_to_cut === "boolean"
        ? readiness.ready_to_cut
        : proj && typeof proj.ready_to_cut === "boolean"
          ? proj.ready_to_cut
          : null;

    renderSevereBlockerBanner(defects);

    if (els.qaCertifiedPill && proj) {
      els.qaCertifiedPill.classList.remove("hidden", "qa-pill--pass", "qa-pill--draft", "qa-pill--fail", "qa-pill--severe");
      if (blocked) {
        els.qaCertifiedPill.textContent = `Blocked · ${defects.length} Severe`;
        els.qaCertifiedPill.classList.add("qa-pill--severe");
        els.qaCertifiedPill.title = defects.map((d) => `[${d.code}] ${d.target} — ${d.message}`).join(" | ");
      } else if (stage === "built" && proj.qa_overall === "PASS" && readyFlag !== false) {
        els.qaCertifiedPill.textContent = `QA ${proj.qa_score} PASS`;
        els.qaCertifiedPill.classList.add("qa-pill--pass");
        els.qaCertifiedPill.title = "All physical QA, WASM scale, and severe-defect checks passed.";
      } else if (stage === "built") {
        els.qaCertifiedPill.textContent = proj.qa_overall === "PASS" ? "Blocked · Review" : `QA ${proj.qa_score || "CHECK"}`;
        els.qaCertifiedPill.classList.add("qa-pill--fail");
        els.qaCertifiedPill.title = "Craft is not ready to cut — inspect QA and Virtual Cricut preflight checks.";
      } else {
        els.qaCertifiedPill.textContent = stage === "adapted" ? "Cardstock Plan Draft" : "Concept Draft";
        els.qaCertifiedPill.classList.add("qa-pill--draft");
        els.qaCertifiedPill.title = "";
      }
    }

    if (els.cricutSendBtn) {
      els.cricutSendBtn.disabled = !hasSvg || blocked;
      els.cricutSendBtn.title = blocked ? CRICUT_SEND_BLOCKED_TOOLTIP : CRICUT_SEND_DEFAULT_TOOLTIP;
    }

    if (els.downloadZipBtn) {
      if (files.bundle_zip) {
        els.downloadZipBtn.textContent = blocked ? "Download Bundle (ZIP · Unverified)" : "Download Bundle (ZIP)";
        els.downloadZipBtn.title = blocked
          ? "Blocked craft ZIP available for inspection only — fix severe defects before cutting."
          : "Download complete cut-ready bundle ZIP";
      } else {
        els.downloadZipBtn.textContent = "Download Bundle (ZIP)";
        els.downloadZipBtn.title = "Build cut-ready layers to generate a downloadable Cricut bundle ZIP";
      }
    }

    if (els.exportSevereWarning) {
      if (blocked) {
        els.exportSevereWarning.textContent =
          `Blocked from Cricut Design Space: ${defects.length} severe defect${defects.length === 1 ? "" : "s"} detected. ` +
          "Download ZIP remains available for inspection only — run Auto-Fix & Re-stage before cutting.";
        els.exportSevereWarning.classList.remove("hidden");
      } else {
        els.exportSevereWarning.textContent = "";
        els.exportSevereWarning.classList.add("hidden");
      }
    }
  }

  /* ------------------------------------------------------------------
   * Virtual Cricut VM Trust Pill & Export Preflight Helpers
   * ------------------------------------------------------------------ */

  function readinessCacheKey(projectId, version) {
    return `${String(projectId || "")}:${String(version || 1)}`;
  }

  function formatVirtualCricutPill(vm) {
    if (!vm || typeof vm !== "object") {
      return {
        label: "Virtual Cricut: Pending",
        status: "muted",
        title: "Build cut-ready layers to run deterministic Joy Xtra blade kinematics & sheet physics checks.",
      };
    }
    const passed = Boolean(vm.passed);
    const score = Math.round(Number(vm.trust_score != null ? vm.trust_score : 0));
    const warns = Number(vm.warning_count != null ? vm.warning_count : vm.warn_count || 0);
    const errs = Number(vm.error_count || 0);
    let label = `Virtual Cricut: ${passed ? "PASS" : "FAIL"} · ${score}/100`;
    if (passed && warns > 0) {
      label += ` · ${warns} warn${warns === 1 ? "" : "s"}`;
    } else if (!passed) {
      label += ` · ${errs} err${errs === 1 ? "" : "s"}${warns > 0 ? `, ${warns} warn${warns === 1 ? "" : "s"}` : ""}`;
    }
    const status = passed ? (warns > 0 ? "warn" : "pass") : "fail";
    const details = [
      vm.cut_order_ok ? "Cut order OK (inner before outer)" : "Cut order warning",
      `Confetti: ${Number(vm.confetti_count || 0)}`,
      vm.est_cut_min != null ? `Est. cut: ~${vm.est_cut_min} min` : "",
    ].filter(Boolean);
    if (Array.isArray(vm.top_findings) && vm.top_findings.length) {
      vm.top_findings.slice(0, 3).forEach((f) => {
        if (f && f.message) details.push(`[${f.severity || "INFO"}] ${f.layer_id ? `${f.layer_id}: ` : ""}${f.message}`);
      });
    }
    return { label, status, title: details.join(" | ") };
  }

  function applyVirtualCricutTrustBadge(el, vm, pendingText = "Virtual Cricut: Checking…") {
    if (!el) return;
    el.classList.remove("trust-badge--pass", "trust-badge--warn", "trust-badge--fail");
    if (el.style) {
      el.style.background = "";
      el.style.color = "";
      el.style.borderColor = "";
    }
    if (!vm) {
      el.textContent = pendingText;
      el.title = "Running deterministic Joy Xtra blade kinematics & sheet physics simulation…";
      return;
    }
    const info = formatVirtualCricutPill(vm);
    el.textContent = info.label;
    el.title = info.title;
    if (info.status === "pass") {
      el.classList.add("trust-badge--pass");
    } else if (info.status === "warn") {
      el.classList.add("trust-badge--warn");
    } else if (info.status === "fail") {
      el.classList.add("trust-badge--fail");
    }
  }

  function ensureExportVmPreflightCard() {
    if (state.vmPreflightEls) return state.vmPreflightEls;
    const panel = els.previewPanelExport || $("preview-panel-export");
    const cricutCard = els.cricutExportCard || $("cricut-export-card");
    if (!panel && !cricutCard) return null;

    const card = document.createElement("section");
    card.id = "virtual-cricut-preflight-card";
    card.className = "workbench-card";

    const head = document.createElement("div");
    head.className = "workbench-card-header";
    const copy = document.createElement("div");
    const h3 = document.createElement("h3");
    h3.textContent = "Virtual Cricut Joy Xtra Preflight";
    const hint = document.createElement("p");
    hint.className = "field-hint";
    hint.textContent = "Deterministic swivel-blade kinematics, cut order & sheet-physics simulation.";
    copy.appendChild(h3);
    copy.appendChild(hint);

    const pill = document.createElement("span");
    pill.id = "export-vm-trust-pill";
    pill.className = "status-pill status-pill--muted";
    const dot = document.createElement("span");
    dot.className = "status-dot";
    const pillText = document.createElement("span");
    pillText.id = "export-vm-trust-text";
    pillText.textContent = "Virtual Cricut: Pending";
    pill.appendChild(dot);
    pill.appendChild(pillText);

    head.appendChild(copy);
    head.appendChild(pill);
    card.appendChild(head);

    const metricsRow = document.createElement("div");
    metricsRow.id = "export-vm-metrics-row";
    metricsRow.className = "trust-badges-row";
    card.appendChild(metricsRow);

    const findingsBox = document.createElement("div");
    findingsBox.id = "export-vm-findings";
    findingsBox.className = "field-hint hidden";
    card.appendChild(findingsBox);

    const scrollHost = panel && typeof panel.querySelector === "function" ? panel.querySelector(".export-scroll") : null;
    if (cricutCard && cricutCard.parentNode && typeof cricutCard.parentNode.insertBefore === "function") {
      cricutCard.parentNode.insertBefore(card, cricutCard);
    } else if (scrollHost && typeof scrollHost.appendChild === "function") {
      scrollHost.appendChild(card);
    } else if (panel && typeof panel.appendChild === "function") {
      panel.appendChild(card);
    } else if (cricutCard && typeof cricutCard.appendChild === "function") {
      cricutCard.appendChild(card);
    }

    state.vmPreflightEls = { card, pill, pillText, metricsRow, findingsBox };
    return state.vmPreflightEls;
  }

  function renderExportVmPreflight(vm, statusHint = null) {
    const ui = ensureExportVmPreflightCard();
    if (!ui) return;
    ui.pill.classList.remove("status-pill--muted", "status-pill--ok", "status-pill--warn", "status-pill--err");
    ui.metricsRow.innerHTML = "";
    ui.findingsBox.innerHTML = "";
    ui.findingsBox.classList.add("hidden");

    if (!vm || typeof vm !== "object") {
      ui.pill.classList.add("status-pill--muted");
      ui.pillText.textContent = statusHint || "Virtual Cricut: Pending";
      ui.pill.title = "Build cut-ready layers to run the Virtual Cricut Joy Xtra simulation.";
      return;
    }

    const info = formatVirtualCricutPill(vm);
    ui.pillText.textContent = info.label;
    ui.pill.title = info.title;
    if (info.status === "pass") ui.pill.classList.add("status-pill--ok");
    else if (info.status === "warn") ui.pill.classList.add("status-pill--warn");
    else ui.pill.classList.add("status-pill--err");

    const chips = [
      { t: vm.cut_order_ok ? "Cut Order OK ✓" : "Cut Order Warning", pass: Boolean(vm.cut_order_ok) },
      { t: `${Number(vm.confetti_count || 0)} Confetti`, pass: Number(vm.confetti_count || 0) === 0 },
      { t: `${Number(vm.error_count || 0)} Err · ${Number(vm.warning_count || 0)} Warn`, pass: Number(vm.error_count || 0) === 0 && Number(vm.warning_count || 0) === 0 },
      { t: `~${vm.est_cut_min != null ? vm.est_cut_min : "—"} min VM cut`, pass: false },
    ];
    chips.forEach((c) => {
      const sp = document.createElement("span");
      sp.className = `trust-badge${c.pass ? " trust-badge--pass" : ""}`;
      sp.textContent = c.t;
      ui.metricsRow.appendChild(sp);
    });

    const findings = Array.isArray(vm.top_findings) ? vm.top_findings.slice(0, 3) : [];
    if (findings.length) {
      ui.findingsBox.textContent = findings
        .map((f) => `[${f.severity || "INFO"}] ${f.layer_id ? `${f.layer_id}: ` : ""}${f.message || f.code || ""}`)
        .join("  ·  ");
      ui.findingsBox.classList.remove("hidden");
    }
  }

  function syncVirtualCricutUiForProject(projectId, version, vm, fallbackText = "Virtual Cricut: Pending") {
    const verStr = String(version || 1);
    state.vmChatBadgeEls.forEach((entry) => {
      if (entry && entry.projectId === projectId && String(entry.version || 1) === verStr) {
        applyVirtualCricutTrustBadge(entry.el, vm, fallbackText);
      }
    });
    if (state.currentProject && state.currentProject.project_id === projectId) {
      renderExportVmPreflight(vm, fallbackText);
    }
  }

  async function loadProjectReadiness(bundle, nonce = state.renderNonce, force = false) {
    if (!bundle || !bundle.project_id) return null;
    const pid = bundle.project_id;
    const ver = bundle.version || 1;
    const key = readinessCacheKey(pid, ver);
    if (!force && state.readinessCache[key]) {
      const cached = state.readinessCache[key];
      syncVirtualCricutUiForProject(pid, ver, cached.virtual_cricut_vm || null);
      if (state.currentProject && state.currentProject.project_id === pid) {
        if (Array.isArray(cached.severe_defects)) {
          state.currentProject.severe_defects = cached.severe_defects;
          state.currentProject.severe_defect_count = cached.severe_defects.length;
        }
        if (typeof cached.ready_to_cut === "boolean") {
          state.currentProject.ready_to_cut = cached.ready_to_cut;
        }
        syncSevereBlockerUi(state.currentProject, cached);
      }
      return cached;
    }
    renderExportVmPreflight(null, "Virtual Cricut: Checking…");
    try {
      const rep = await apiFetch(`/api/projects/${encodeURIComponent(pid)}/readiness`);
      if (nonce !== state.renderNonce) return null;
      if (rep && typeof rep === "object") {
        state.readinessCache[key] = rep;
        if (rep.virtual_cricut_vm) {
          syncVirtualCricutUiForProject(pid, ver, rep.virtual_cricut_vm);
        } else {
          syncVirtualCricutUiForProject(pid, ver, null, "Virtual Cricut: Pending");
        }
        if (state.currentProject && state.currentProject.project_id === pid) {
          if (Array.isArray(rep.severe_defects)) {
            state.currentProject.severe_defects = rep.severe_defects;
            state.currentProject.severe_defect_count = rep.severe_defects.length;
          }
          if (typeof rep.ready_to_cut === "boolean") {
            state.currentProject.ready_to_cut = rep.ready_to_cut;
          }
          syncSevereBlockerUi(state.currentProject, rep);
        }
      } else {
        syncVirtualCricutUiForProject(pid, ver, null, "Virtual Cricut: Pending");
      }
      return rep;
    } catch (_e) {
      if (nonce === state.renderNonce) {
        syncVirtualCricutUiForProject(pid, ver, null, "Virtual Cricut: Pending");
      }
      return null;
    }
  }

  /* ------------------------------------------------------------------
   * SSE Streaming Transport (fetch + ReadableStream)
   * ------------------------------------------------------------------ */

  async function streamSseRequest(url, fetchOpts, { onEvent, onOpen, timeoutMs = 360000 } = {}) {
    if (IS_MCP_APP_HOST) {
      if (typeof onOpen === "function") onOpen();
      if (typeof onEvent === "function") {
        onEvent({ type: "tool_status", label: "Running studio stage…", detail: "Executing in VibeCut MCP runtime", progress_pct: 42 });
      }
      const res = await mcpApiFetch(url, fetchOpts);
      if (typeof onEvent === "function") {
        onEvent({ type: "tool_status", label: "Completed", detail: "", progress_pct: 100 });
      }
      return res;
    }
    const controller = new AbortController();
    state.abortController = controller;
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    let terminalPayload = null;
    let streamError = null;

    function processFrame(rawFrame) {
      const dataLines = [];
      for (const line of rawFrame.split(/\r?\n/)) {
        if (!line || line.startsWith(":")) continue;
        if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
      }
      if (!dataLines.length) return;
      let ev = null;
      try {
        ev = JSON.parse(dataLines.join("\n"));
      } catch (_e) {
        return;
      }
      if (!ev || typeof ev !== "object") return;
      if (ev.type === "complete") {
        terminalPayload = ev;
      } else if (ev.type === "error") {
        streamError = new Error(formatApiErrorDetail(ev, "Studio procedure failed."));
        streamError.status = ev.status_code || 500;
        streamError.payload = ev;
      }
      if (typeof onEvent === "function") onEvent(ev);
    }

    try {
      const resp = await fetch(url, { ...fetchOpts, signal: controller.signal });
      if (!resp.ok) {
        let errBody = null;
        try {
          errBody = await resp.json();
        } catch (_e) {
          errBody = null;
        }
        const err = new Error(formatApiErrorDetail(errBody, `HTTP ${resp.status}`));
        err.status = resp.status;
        err.payload = errBody;
        throw err;
      }
      if (typeof onOpen === "function") onOpen();
      const ct = (resp.headers && typeof resp.headers.get === "function" ? resp.headers.get("content-type") : "") || "";
      if (ct.includes("application/json")) {
        return await resp.json();
      }
      if (resp.body && typeof resp.body.getReader === "function") {
        const reader = resp.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buf = "";
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          const frames = buf.split(/\r?\n\r?\n/);
          buf = frames.pop() || "";
          for (const f of frames) processFrame(f);
        }
        if (buf.trim()) processFrame(buf);
      } else {
        const fullTxt = await resp.text();
        for (const f of fullTxt.split(/\r?\n\r?\n/)) processFrame(f);
      }
      if (streamError) throw streamError;
      if (!terminalPayload) throw new Error("Stream closed before returning a result.");
      return terminalPayload;
    } finally {
      clearTimeout(timer);
      if (state.abortController === controller) state.abortController = null;
    }
  }

  /* ------------------------------------------------------------------
   * Inline Tool Activity, Live Thinking Traces & Agentic Message Queue
   * ------------------------------------------------------------------ */

  const TRACE_STAGE_LABELS = {
    brief: "Brief",
    artwork: "Concept Art",
    adapt: "Director Plan",
    parse: "Layer Stack",
    decompose: "Layer CSG",
    shape: "Peel & Frame",
    compile: "Foam & SVG",
    certify: "Joy Xtra QA",
    render: "Bundle",
    swarm: "Critique",
  };

  function ensureActiveTrace(initialLabel = "", initialDetail = "") {
    if (!state.activeTrace) {
      state.activeTrace = {
        startedAtMs: Date.now(),
        stages: [],
        stageMap: {},
        steps: [],
        latestPreview: null,
      };
    }
    if (initialLabel) {
      recordTraceStep("Studio", initialLabel, { detail: initialDetail });
    }
    return state.activeTrace;
  }

  function upsertTraceStage(stageId, label, status = "pending") {
    const tr = ensureActiveTrace();
    const id = String(stageId || "").trim();
    if (!id) return;
    if (!tr.stageMap[id]) {
      const entry = {
        id,
        label: label || TRACE_STAGE_LABELS[id] || id,
        status: status || "pending",
      };
      tr.stageMap[id] = entry;
      tr.stages.push(entry);
    } else {
      if (label) tr.stageMap[id].label = label;
      if (status) tr.stageMap[id].status = status;
    }
  }

  function recordTraceStep(tag, message, { detail = "", elapsedMs = null } = {}) {
    const msg = String(message || "").trim();
    if (!msg) return;
    const tr = ensureActiveTrace();
    const cleanTag = String(tag || "Studio").trim();
    const cleanDetail = String(detail || "").trim();
    const combined = cleanDetail && cleanDetail !== msg && !msg.includes(cleanDetail)
      ? `${msg} — ${cleanDetail}`
      : msg;
    const prev = tr.steps.length ? tr.steps[tr.steps.length - 1] : null;
    const relMs = elapsedMs != null ? Math.max(0, Number(elapsedMs)) : Math.max(0, Date.now() - tr.startedAtMs);
    if (prev && prev.tag === cleanTag && prev.text === combined) {
      prev.elapsedMs = relMs;
      return;
    }
    tr.steps.push({
      tag: cleanTag,
      text: combined,
      elapsedMs: relMs,
    });
    if (tr.steps.length > 36) {
      tr.steps.splice(0, tr.steps.length - 36);
    }
    renderLiveTraceUi();
  }

  function updateTraceLivePreview(preview) {
    if (!preview || typeof preview !== "object") return;
    const cleanUrl = sanitizeSafeUrl(preview.data_url, { allowDataRaster: true });
    if (!cleanUrl) return;
    const tr = ensureActiveTrace();
    tr.latestPreview = {
      dataUrl: cleanUrl,
      label: safeStr(preview.label || preview.slot, "Live stack") || "Live stack",
      caption: safeStr(preview.caption),
    };
    renderLiveTraceUi();
  }

  function renderLiveTraceUi() {
    const tr = state.activeTrace;
    if (els.toolThinkingDrawer) {
      els.toolThinkingDrawer.classList.toggle("hidden", !state.traceExpanded || !tr || !tr.steps.length);
    }
    if (els.toolTraceToggleBtn) {
      els.toolTraceToggleBtn.setAttribute("aria-expanded", state.traceExpanded ? "true" : "false");
      const cnt = tr && tr.steps ? tr.steps.length : 0;
      els.toolTraceToggleBtn.textContent = `${state.traceExpanded ? "Trace ▾" : "Trace ▸"}${cnt ? ` (${cnt})` : ""}`;
    }
    if (els.toolStagePills) {
      if (!tr || !tr.stages.length) {
        els.toolStagePills.innerHTML = "";
        els.toolStagePills.classList.add("hidden");
      } else {
        els.toolStagePills.innerHTML = "";
        tr.stages.forEach((st) => {
          const pill = document.createElement("span");
          const mod =
            st.status === "done"
              ? " tool-stage-pill--done"
              : st.status === "retrying"
                ? " tool-stage-pill--retrying"
                : st.status === "active"
                  ? " tool-stage-pill--active"
                  : "";
          pill.className = `tool-stage-pill${mod}`;
          const prefix = st.status === "done" ? "✓ " : st.status === "active" ? "● " : st.status === "retrying" ? "↻ " : "";
          pill.textContent = `${prefix}${st.label}`;
          els.toolStagePills.appendChild(pill);
        });
        els.toolStagePills.classList.remove("hidden");
      }
    }
    if (els.toolTraceLog) {
      els.toolTraceLog.innerHTML = "";
      const recent = tr && Array.isArray(tr.steps) ? tr.steps.slice(-7) : [];
      recent.forEach((step) => {
        const li = document.createElement("li");
        li.className = "tool-trace-item";
        const tagEl = document.createElement("span");
        tagEl.className = "tool-trace-tag";
        tagEl.textContent = step.tag;
        const txtEl = document.createElement("span");
        txtEl.className = "tool-trace-text";
        txtEl.textContent = step.text;
        const tmEl = document.createElement("span");
        tmEl.className = "tool-trace-time";
        tmEl.textContent = `+${(Number(step.elapsedMs || 0) / 1000).toFixed(1)}s`;
        li.appendChild(tagEl);
        li.appendChild(txtEl);
        li.appendChild(tmEl);
        els.toolTraceLog.appendChild(li);
      });
      els.toolTraceLog.scrollTop = els.toolTraceLog.scrollHeight;
    }
    if (els.toolLivePreviewWrap) {
      if (state.busy && tr && tr.latestPreview && tr.latestPreview.dataUrl) {
        let imgEl = typeof els.toolLivePreviewWrap.querySelector === "function"
          ? els.toolLivePreviewWrap.querySelector("img.tool-live-preview-img")
          : null;
        let capEl = typeof els.toolLivePreviewWrap.querySelector === "function"
          ? els.toolLivePreviewWrap.querySelector("span.tool-live-preview-caption")
          : null;
        if (!imgEl) {
          els.toolLivePreviewWrap.innerHTML = "";
          imgEl = document.createElement("img");
          imgEl.className = "tool-live-preview-img";
          imgEl.alt = "Live cardstock stage preview";
          capEl = document.createElement("span");
          capEl.className = "tool-live-preview-caption";
          els.toolLivePreviewWrap.appendChild(imgEl);
          els.toolLivePreviewWrap.appendChild(capEl);
        }
        imgEl.src = tr.latestPreview.dataUrl;
        if (capEl) capEl.textContent = tr.latestPreview.label || "Live";
        els.toolLivePreviewWrap.classList.remove("hidden");
      } else {
        els.toolLivePreviewWrap.innerHTML = "";
        els.toolLivePreviewWrap.classList.add("hidden");
      }
    }
  }

  function consumeActiveTraceSnapshot(project = null) {
    const tr = state.activeTrace;
    state.activeTrace = null;
    const steps = tr && Array.isArray(tr.steps) ? tr.steps.slice() : [];
    if (project && Array.isArray(project.orchestration_trace) && project.orchestration_trace.length) {
      project.orchestration_trace.slice(0, 4).forEach((rd, idx) => {
        if (!rd || typeof rd !== "object") return;
        const rNum = rd.round != null ? rd.round : idx + 1;
        const qa = rd.qa_score || "";
        const note = rd.summary || rd.critique_summary || rd.decision || "";
        if (qa || note) {
          const summaryTxt = [qa ? `QA ${qa}` : "", note].filter(Boolean).join(" · ");
          if (summaryTxt && !steps.some((s) => s.text.includes(summaryTxt))) {
            steps.push({ tag: `Round ${rNum}`, text: summaryTxt, elapsedMs: 0 });
          }
        }
      });
    }
    return steps.length ? { steps } : null;
  }

  function buildThinkingTraceDisclosureEl(snapshot) {
    if (!snapshot || !Array.isArray(snapshot.steps) || !snapshot.steps.length) return null;
    const details = document.createElement("details");
    details.className = "thinking-trace-details";
    const summary = document.createElement("summary");
    summary.className = "thinking-trace-summary";
    const stepCount = snapshot.steps.length;
    summary.textContent = `Studio Thinking & Trace · ${stepCount} step${stepCount === 1 ? "" : "s"}`;
    details.appendChild(summary);

    const list = document.createElement("ol");
    list.className = "thinking-trace-list";
    snapshot.steps.forEach((step) => {
      const li = document.createElement("li");
      li.className = "thinking-trace-row";
      const tag = document.createElement("span");
      tag.className = "tool-trace-tag";
      tag.textContent = step.tag || "Studio";
      const txt = document.createElement("span");
      txt.className = "tool-trace-text";
      txt.textContent = step.text || "";
      li.appendChild(tag);
      li.appendChild(txt);
      if (step.elapsedMs != null && Number(step.elapsedMs) > 0) {
        const tm = document.createElement("span");
        tm.className = "tool-trace-time";
        tm.textContent = `+${(Number(step.elapsedMs) / 1000).toFixed(1)}s`;
        li.appendChild(tm);
      }
      list.appendChild(li);
    });
    details.appendChild(list);
    return details;
  }

  function syncMcpQueuedContext() {
    if (!IS_MCP_APP_HOST || !getHostCapabilities().updateModelContext) return;
    const blocks = state.messageQueue.map((item, idx) => ({
      type: "text",
      text: `[Queued VibeCut Instruction #${idx + 1}] ${item.text}`,
      _meta: {
        "com.google.antigravity/ui": {
          label: `Queued #${idx + 1}: ${item.text.slice(0, 32)}${item.text.length > 32 ? "…" : ""}`,
          group: { label: `VibeCut Queue (${state.messageQueue.length})` },
        },
      },
    }));
    mcpUpdateModelContext(blocks).catch(() => {});
  }

  function renderMessageQueueTray() {
    if (!els.chatQueueTray || !els.chatQueueList) return;
    const q = state.messageQueue;
    els.chatQueueTray.classList.toggle("hidden", q.length === 0);
    if (els.chatQueueTitle) {
      els.chatQueueTitle.textContent = `Queued (${q.length})`;
    }
    els.chatQueueList.innerHTML = "";
    q.forEach((item, idx) => {
      const row = document.createElement("div");
      row.className = "chat-queue-item";
      row.dataset.queueId = String(item.id);

      const badge = document.createElement("span");
      badge.className = "chat-queue-badge";
      badge.textContent = `#${idx + 1}`;

      const txt = document.createElement("span");
      txt.className = "chat-queue-text";
      txt.textContent = item.text;
      txt.title = item.text;

      const actions = document.createElement("div");
      actions.className = "chat-queue-actions";

      const nowBtn = document.createElement("button");
      nowBtn.type = "button";
      nowBtn.className = "btn btn-secondary btn-xs";
      nowBtn.textContent = "Send Now";
      nowBtn.title = "Interrupt current step and run this instruction immediately";
      nowBtn.addEventListener("click", () => {
        sendImmediatelyAndSteer(item.text, { fromQueueId: item.id, explicitRegions: item.regions || null });
      });

      const editBtn = document.createElement("button");
      editBtn.type = "button";
      editBtn.className = "btn btn-ghost btn-xs";
      editBtn.textContent = "Edit";
      editBtn.addEventListener("click", () => {
        removeQueuedMessage(item.id);
        if (els.chatInput) {
          els.chatInput.value = item.text;
          autoResizeChatInput();
          safeFocus(els.chatInput);
        }
      });

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn btn-ghost btn-xs";
      delBtn.textContent = "×";
      delBtn.title = "Remove queued message";
      delBtn.setAttribute("aria-label", `Remove queued message ${idx + 1}`);
      delBtn.addEventListener("click", () => removeQueuedMessage(item.id));

      actions.appendChild(nowBtn);
      actions.appendChild(editBtn);
      actions.appendChild(delBtn);

      row.appendChild(badge);
      row.appendChild(txt);
      row.appendChild(actions);
      els.chatQueueList.appendChild(row);
    });
    syncMcpQueuedContext();
  }

  function syncComposerBusyAndQueueUi() {
    // Keep #chat-send-btn ALWAYS enabled so users can queue thoughts while a build is running
    if (els.chatSendBtn) {
      els.chatSendBtn.disabled = false;
      if (state.busy) {
        els.chatSendBtn.textContent = state.messageQueue.length ? `Queue (${state.messageQueue.length + 1})` : "Queue";
        els.chatSendBtn.title = "Add to message queue — runs automatically after current step (Enter)";
      } else {
        els.chatSendBtn.textContent = "Cut Brief \u21B5";
        els.chatSendBtn.title = "Submit VibeCut relief brief (Enter)";
      }
    }
    if (els.chatSendNowBtn) {
      els.chatSendNowBtn.classList.toggle("hidden", !state.busy);
    }
    if (els.chatAgentSendBtn) {
      const canMessageHost = Boolean(IS_MCP_APP_HOST && getHostCapabilities().message);
      els.chatAgentSendBtn.classList.toggle("hidden", !canMessageHost);
    }
  }

  function snapshotRegionsList(regions) {
    if (!Array.isArray(regions) || !regions.length) return null;
    return regions.map((p) => ({
      ...p,
      bbox_1000: Array.isArray(p.bbox_1000) ? [...p.bbox_1000] : [250, 250, 550, 550],
    }));
  }

  function enqueueUserMessage(rawText, explicitRegions = null) {
    const rawMsg = String(rawText != null ? rawText : (els.chatInput ? els.chatInput.value : "")).trim();
    const activeRegions = Array.isArray(explicitRegions)
      ? explicitRegions
      : instruments && typeof instruments.getActiveRegionAnnotations === "function"
        ? instruments.getActiveRegionAnnotations()
        : [];
    const fallbackRegMsg =
      !rawMsg && activeRegions.length
        ? activeRegions
            .map((r) => `Region #${r.id} (${r.label}): ${r.comment || "refine highlighted area"}`)
            .join("; ")
        : "";
    const text = rawMsg || fallbackRegMsg;
    if (!text) return null;
    if (els.chatInput && rawText == null) {
      els.chatInput.value = "";
      autoResizeChatInput();
    }
    const regionsSnap = snapshotRegionsList(activeRegions);
    if (regionsSnap && instruments && typeof instruments.clearRegionAnnotations === "function") {
      instruments.clearRegionAnnotations();
    }
    hideWelcome();
    const item = {
      id: state.nextQueueId++,
      text,
      regions: regionsSnap,
      createdAt: Date.now(),
    };
    state.messageQueue.push(item);
    renderMessageQueueTray();
    syncComposerBusyAndQueueUi();
    if (!state.busy) {
      scheduleQueueDrain();
    }
    return item;
  }

  function removeQueuedMessage(queueId) {
    const idx = state.messageQueue.findIndex((m) => m.id === queueId);
    if (idx === -1) return null;
    const [removed] = state.messageQueue.splice(idx, 1);
    renderMessageQueueTray();
    syncComposerBusyAndQueueUi();
    return removed;
  }

  function clearMessageQueue() {
    if (!state.messageQueue.length) return;
    state.messageQueue = [];
    renderMessageQueueTray();
    syncComposerBusyAndQueueUi();
  }

  function abortActiveInFlightWork(reason = "Steered by immediate user instruction") {
    state.requestSeq += 1;
    if (state.activeTrace) {
      recordTraceStep("Steer", reason);
    }
    if (state.chatTurnAbortController) {
      try {
        state.chatTurnAbortController.abort();
      } catch (_e) {}
      state.chatTurnAbortController = null;
    }
    if (state.abortController) {
      try {
        state.abortController.abort();
      } catch (_e) {}
      state.abortController = null;
    }
  }

  function sendImmediatelyAndSteer(rawText = null, { fromQueueId = null, explicitRegions = null } = {}) {
    let text = "";
    let regions = snapshotRegionsList(explicitRegions);
    if (fromQueueId != null) {
      const removed = removeQueuedMessage(fromQueueId);
      text = String(rawText != null ? rawText : (removed ? removed.text : "")).trim();
      if (!regions && removed && removed.regions) {
        regions = snapshotRegionsList(removed.regions);
      }
    } else if (rawText != null) {
      text = String(rawText).trim();
    } else {
      const typed = els.chatInput ? String(els.chatInput.value || "").trim() : "";
      const liveRegions =
        !regions && instruments && typeof instruments.getActiveRegionAnnotations === "function"
          ? instruments.getActiveRegionAnnotations()
          : [];
      if (typed || liveRegions.length) {
        const fallbackRegMsg =
          !typed && liveRegions.length
            ? liveRegions
                .map((r) => `Region #${r.id} (${r.label}): ${r.comment || "refine highlighted area"}`)
                .join("; ")
            : "";
        text = typed || fallbackRegMsg;
        if (liveRegions.length) {
          regions = snapshotRegionsList(liveRegions);
          if (instruments && typeof instruments.clearRegionAnnotations === "function") {
            instruments.clearRegionAnnotations();
          }
        }
        if (els.chatInput) {
          els.chatInput.value = "";
          autoResizeChatInput();
        }
      } else if (state.messageQueue.length > 0) {
        const first = state.messageQueue.shift();
        renderMessageQueueTray();
        text = first ? first.text : "";
        regions = first && first.regions ? snapshotRegionsList(first.regions) : null;
      }
    }
    if (!text) return;

    if (state.queueDrainTimer) {
      clearTimeout(state.queueDrainTimer);
      state.queueDrainTimer = null;
    }

    if (!state.busy) {
      handleChatSend(text, regions);
      return;
    }

    state.immediateSteerMessage = text;
    state.immediateSteerRegions = regions;
    abortActiveInFlightWork(`Interrupted active run to apply immediate instruction: "${text.slice(0, 72)}"`);
    const interruptedTrace = consumeActiveTraceSnapshot();
    if (interruptedTrace && els.chatMessages) {
      const noteRow = document.createElement("div");
      noteRow.className = "msg-row msg-row--assistant";
      const det = buildThinkingTraceDisclosureEl(interruptedTrace);
      if (det) {
        const sum = det.querySelector(".thinking-trace-summary");
        if (sum) sum.textContent = `Steered Mid-Run · ${interruptedTrace.steps.length} step${interruptedTrace.steps.length === 1 ? "" : "s"} before interrupt`;
        noteRow.appendChild(det);
        els.chatMessages.appendChild(noteRow);
      }
    }
    setBusy(false);
  }

  async function handleSendToHostAgent() {
    const typed = els.chatInput ? String(els.chatInput.value || "").trim() : "";
    const queuedTexts = state.messageQueue.map((m) => m.text);
    const parts = [];
    if (typed) parts.push(typed);
    if (queuedTexts.length) parts.push(...queuedTexts);
    const payloadText = parts.join("\n").trim();
    if (!payloadText) {
      showToast("Type or queue an instruction to send to the host agent.", "info");
      return;
    }
    if (els.chatInput) {
      els.chatInput.value = "";
      autoResizeChatInput();
    }
    clearMessageQueue();
    appendUserMessage(`[Sent to Host Agent] ${payloadText}`);
    try {
      await mcpSendHostMessage(payloadText);
      showToast("Dispatched instruction directly to host agent.", "success");
    } catch (err) {
      showToast((err && err.message) || "Could not message host agent.", "error");
    }
  }

  function scheduleQueueDrain() {
    if (state.busy) return;
    if (state.queueDrainTimer) clearTimeout(state.queueDrainTimer);
    if (!state.immediateSteerMessage && state.messageQueue.length === 0) return;
    state.queueDrainTimer = setTimeout(() => {
      state.queueDrainTimer = null;
      if (state.busy) return;
      if (state.immediateSteerMessage) {
        const msg = state.immediateSteerMessage;
        const regs = state.immediateSteerRegions;
        state.immediateSteerMessage = null;
        state.immediateSteerRegions = null;
        handleChatSend(msg, regs);
        return;
      }
      if (state.messageQueue.length > 0) {
        const nextItem = state.messageQueue.shift();
        renderMessageQueueTray();
        syncComposerBusyAndQueueUi();
        if (nextItem && nextItem.text) {
          handleChatSend(nextItem.text, nextItem.regions || null);
        }
      }
    }, 10);
  }

  function setBusy(busy, label = "Working in studio…", detail = "") {
    const wasBusy = state.busy;
    state.busy = Boolean(busy);
    syncComposerBusyAndQueueUi();
    if (els.draftSketchBtn) els.draftSketchBtn.disabled = state.busy;
    if (els.draftBuildBtn) els.draftBuildBtn.disabled = state.busy;
    if (els.generateBtn) els.generateBtn.disabled = state.busy;
    if (els.reconvertBtn) els.reconvertBtn.disabled = state.busy;
    if (els.applyEditBtn) els.applyEditBtn.disabled = state.busy;
    if (els.btnAutofixSevere) els.btnAutofixSevere.disabled = state.busy || !state.currentProject;
    if (els.sidebarApplyBtn) els.sidebarApplyBtn.disabled = state.busy || !state.dirtyControls.size;
    if (els.stageBuildCutBtn) els.stageBuildCutBtn.disabled = state.busy;

    if (els.chatToolActivity) {
      els.chatToolActivity.classList.toggle("hidden", !state.busy);
    }
    if (state.busy) {
      if (!wasBusy) {
        state.activeTrace = null;
        ensureActiveTrace(label, detail);
        state.elapsedStartMs = Date.now();
        if (els.toolProgressFill && els.toolProgressFill.style) els.toolProgressFill.style.width = "14%";
        if (els.toolActivityPhysics) {
          els.toolActivityPhysics.innerHTML = "";
          els.toolActivityPhysics.classList.add("hidden");
        }
        if (els.toolActivityElapsed) els.toolActivityElapsed.textContent = "0s";
        if (state.elapsedTimer) clearInterval(state.elapsedTimer);
        state.elapsedTimer = setInterval(() => {
          if (els.toolActivityElapsed) {
            els.toolActivityElapsed.textContent = `${Math.floor((Date.now() - state.elapsedStartMs) / 1000)}s`;
          }
        }, 1000);
      } else {
        recordTraceStep("Stage", label, { detail });
      }
      if (els.toolActivityLabel) els.toolActivityLabel.textContent = label;
      if (els.toolActivityDetail) els.toolActivityDetail.textContent = detail;
      renderLiveTraceUi();
      scrollChatToBottom();
    } else {
      if (state.elapsedTimer) {
        clearInterval(state.elapsedTimer);
        state.elapsedTimer = null;
      }
      if (els.toolLivePreviewWrap) {
        els.toolLivePreviewWrap.innerHTML = "";
        els.toolLivePreviewWrap.classList.add("hidden");
      }
      scheduleQueueDrain();
    }
  }

  function handleStreamActivityEvent(ev) {
    if (!ev || typeof ev !== "object") return;
    if (ev.type === "plan") {
      ensureActiveTrace();
      if (Array.isArray(ev.stages)) {
        ev.stages.forEach((st) => {
          if (st && st.id) {
            upsertTraceStage(st.id, st.label || TRACE_STAGE_LABELS[st.id] || st.id, "pending");
          }
        });
      }
      if (ev.initial_adapted_preview) updateTraceLivePreview(ev.initial_adapted_preview);
      else if (ev.initial_preview) updateTraceLivePreview(ev.initial_preview);
      const stageNames = Array.isArray(ev.stages) ? ev.stages.map((s) => s.label).filter(Boolean).join(" → ") : "";
      if (stageNames) {
        recordTraceStep("Plan", `Pipeline roadmap: ${stageNames}`, { elapsedMs: ev.elapsed_ms });
      }
      renderLiveTraceUi();
      return;
    }
    if (ev.type === "preview" && ev.preview) {
      updateTraceLivePreview(ev.preview);
      return;
    }
    if (ev.type === "tool_status") {
      if (els.toolActivityLabel && ev.label) els.toolActivityLabel.textContent = ev.label;
      if (els.toolActivityDetail && ev.detail) els.toolActivityDetail.textContent = ev.detail;
      if (els.toolProgressFill && els.toolProgressFill.style && ev.progress_pct != null) {
        els.toolProgressFill.style.width = `${Math.max(8, Math.min(98, Number(ev.progress_pct)))}%`;
      }
      recordTraceStep("Tool", ev.label || "Running studio tool", {
        detail: ev.detail || "",
        elapsedMs: ev.elapsed_ms,
      });
    } else if (ev.type === "stage") {
      const msg = ev.message || ev.label || "Shaping cardstock layers…";
      if (els.toolActivityLabel) els.toolActivityLabel.textContent = msg;
      if (els.toolActivityDetail && ev.detail) els.toolActivityDetail.textContent = ev.detail;
      if (els.toolProgressFill && els.toolProgressFill.style && ev.progress_pct != null) {
        els.toolProgressFill.style.width = `${Math.max(10, Math.min(98, Number(ev.progress_pct)))}%`;
      }
      if (ev.stage_id) {
        upsertTraceStage(ev.stage_id, TRACE_STAGE_LABELS[ev.stage_id] || null, ev.status || "active");
      }
      if (ev.preview) {
        updateTraceLivePreview(ev.preview);
      }
      const tag = TRACE_STAGE_LABELS[ev.stage_id] || ev.rule || "Stage";
      if (ev.status !== "done" || ev.detail) {
        recordTraceStep(tag, ev.status === "done" && ev.detail ? ev.detail : msg, {
          detail: ev.status === "done" ? "" : (ev.detail || ""),
          elapsedMs: ev.elapsed_ms,
        });
      }
      if (ev.adaptation_plan && typeof ev.adaptation_plan === "object") {
        const essence = String(ev.adaptation_plan.subject_essence || "").trim();
        const dNotes = String(ev.adaptation_plan.director_notes || "").trim();
        if (essence) recordTraceStep("Director", essence, { elapsedMs: ev.elapsed_ms });
        if (dNotes) recordTraceStep("Director", dNotes, { elapsedMs: ev.elapsed_ms });
      }
      renderLiveTraceUi();
    } else if (ev.type === "orchestration") {
      if (els.toolActivityLabel && ev.message) els.toolActivityLabel.textContent = ev.message;
      if (els.toolActivityDetail && ev.detail) els.toolActivityDetail.textContent = ev.detail;
      if (els.toolProgressFill && els.toolProgressFill.style && ev.progress_pct != null) {
        els.toolProgressFill.style.width = `${Math.max(55, Math.min(98, Number(ev.progress_pct)))}%`;
      }
      if (ev.preview) updateTraceLivePreview(ev.preview);
      const md = ev.metadata || {};
      const badges = [];
      if (md.qa_score) badges.push(`QA ${md.qa_score}`);
      if (md.foam && md.foam.distinct_foam_z_levels) badges.push(`${md.foam.distinct_foam_z_levels} foam Z-levels`);
      if (md.peel && md.peel.min_neck_mm != null) badges.push(`min neck ${Number(md.peel.min_neck_mm).toFixed(1)} mm`);
      if (md.cut && md.cut.est_cut_min != null) badges.push(`~${md.cut.est_cut_min} min cut`);
      if (badges.length && els.toolActivityPhysics) {
        els.toolActivityPhysics.textContent = badges.join("  ·  ");
        els.toolActivityPhysics.classList.remove("hidden");
      }
      const rTag = ev.round_idx ? `Round ${ev.round_idx}` : "Swarm";
      recordTraceStep(rTag, ev.message || ev.detail || "Critique & refinement", {
        detail: badges.join(" · "),
        elapsedMs: ev.elapsed_ms,
      });
    }
    scrollChatToBottom();
  }

  /* ------------------------------------------------------------------
   * Chat Rendering: Prose, Brief Cards, Inline Mockup Cards, Quick Replies
   * ------------------------------------------------------------------ */

  function scrollChatToBottom() {
    if (els.chatScroll) {
      els.chatScroll.scrollTop = els.chatScroll.scrollHeight;
    }
  }

  function hideWelcome() {
    if (els.chatWelcome) els.chatWelcome.classList.add("hidden");
  }

  function appendInlineFormatted(parent, text) {
    const parts = String(text || "").split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
    parts.forEach((part) => {
      if (!part) return;
      if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
        const strong = document.createElement("strong");
        strong.textContent = part.slice(2, -2);
        parent.appendChild(strong);
      } else if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
        const code = document.createElement("code");
        code.textContent = part.slice(1, -1);
        parent.appendChild(code);
      } else if (typeof document.createTextNode === "function") {
        parent.appendChild(document.createTextNode(part));
      } else {
        const span = document.createElement("span");
        span.textContent = part;
        parent.appendChild(span);
      }
    });
  }

  function renderFormattedProse(container, rawText) {
    const normalized = String(rawText || "").replace(/\r\n?/g, "\n");
    const lines = normalized.split("\n");
    let currentList = null;
    let textBuf = [];

    const flushText = () => {
      if (!textBuf.length) return;
      const p = document.createElement("p");
      textBuf.forEach((ln, idx) => {
        if (idx > 0) p.appendChild(document.createElement("br"));
        appendInlineFormatted(p, ln);
      });
      container.appendChild(p);
      textBuf = [];
    };

    const flushList = () => {
      if (!currentList) return;
      container.appendChild(currentList);
      currentList = null;
    };

    lines.forEach((line) => {
      const bulletMatch = line.match(/^\s*[-*•]\s+(.+)$/);
      if (bulletMatch) {
        flushText();
        if (!currentList) currentList = document.createElement("ul");
        const li = document.createElement("li");
        appendInlineFormatted(li, bulletMatch[1]);
        currentList.appendChild(li);
      } else if (!line.trim()) {
        flushList();
        flushText();
      } else {
        flushList();
        textBuf.push(line);
      }
    });
    flushList();
    flushText();
  }

  function appendUserMessage(text, imageUrl = null) {
    hideWelcome();
    if (!els.chatMessages) return;
    const row = document.createElement("div");
    row.className = "msg-row msg-row--user";
    const bubble = document.createElement("div");
    bubble.className = "msg-bubble msg-bubble--user";
    const cleanImgUrl = sanitizeSafeUrl(imageUrl, { allowDataRaster: true });
    if (cleanImgUrl) {
      const img = document.createElement("img");
      img.src = cleanImgUrl;
      img.alt = "Attached illustration";
      if (img.style) {
        img.style.maxWidth = "180px";
        img.style.borderRadius = "8px";
        img.style.display = "block";
        img.style.marginBottom = "6px";
      }
      bubble.appendChild(img);
    }
    const p = document.createElement("span");
    p.textContent = text;
    bubble.appendChild(p);
    row.appendChild(bubble);
    els.chatMessages.appendChild(row);
    state.chatHistory.push({ role: "user", content: text });
    syncWorkspaceLayout();
    scrollChatToBottom();
  }

  function clearStaleQuickReplies() {
    $$(".quick-replies-row", els.chatMessages).forEach((el) => el.remove());
  }

  function appendQuickReplies(container, replies) {
    if (!Array.isArray(replies) || !replies.length) return;
    clearStaleQuickReplies();
    const wrap = document.createElement("div");
    wrap.className = "quick-replies-row";
    replies.slice(0, 4).forEach((qr) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "quick-reply-pill";
      btn.textContent = qr.label;
      if (qr.control_key) btn.dataset.controlKey = String(qr.control_key);
      btn.addEventListener("click", () => {
        if (state.busy) {
          enqueueUserMessage(qr.message || qr.label);
          return;
        }
        if (qr.control_key) revealControls([qr.control_key]);
        if (qr.spec_patch && typeof qr.spec_patch === "object") {
          state.draftSpec = { ...state.draftSpec, ...qr.spec_patch };
          syncControlsFromDraftSpec(state.draftSpec);
        }
        if (qr.run_tool) {
          appendUserMessage(qr.message || qr.label);
          executeAssistantTool(qr.run_tool, qr.args || {}, qr.message || qr.label);
        } else {
          handleChatSend(qr.message || qr.label);
        }
      });
      wrap.appendChild(btn);
    });
    container.appendChild(wrap);
  }

  function appendAssistantMessage(
    text,
    { meta = "", briefSpec = null, suggestedAction = null, quickReplies = null, readiness = null, traceSnapshot = null } = {}
  ) {
    hideWelcome();
    if (!els.chatMessages) return null;
    const row = document.createElement("div");
    row.className = "msg-row msg-row--assistant";

    const traceEl = buildThinkingTraceDisclosureEl(traceSnapshot);
    if (traceEl) {
      row.appendChild(traceEl);
    }

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble msg-bubble--assistant";
    renderFormattedProse(bubble, text);
    row.appendChild(bubble);

    if (meta) {
      const metaEl = document.createElement("span");
      metaEl.className = "msg-meta";
      metaEl.textContent = meta;
      row.appendChild(metaEl);
    }

    if (briefSpec) {
      const card = document.createElement("div");
      card.className = "brief-pill-card";
      const pillRow = document.createElement("div");
      pillRow.className = "brief-pill-row";
      const preset = briefSpec.size_preset || sizePresetFromDims(briefSpec.w_mm, briefSpec.h_mm);
      const chips = [
        SIZE_PRESETS[preset] ? SIZE_PRESETS[preset].label : `${Math.round(briefSpec.w_mm || 127)}×${Math.round(briefSpec.h_mm || 178)} mm`,
        briefSpec.frame_shape && briefSpec.frame_shape !== "none" ? `${briefSpec.frame_shape} frame` : "Frameless",
        `${briefSpec.max_layers || 10} layers`,
        briefSpec.enable_pen_accents ? "Joy Pen" : "Cut-Only",
      ];
      if (briefSpec.custom_text) chips.push(`"${briefSpec.custom_text}"`);
      if (Array.isArray(briefSpec.custom_palette) && briefSpec.custom_palette.length >= 2) {
        chips.push(`${briefSpec.custom_palette.length} locked swatches`);
      }
      chips.forEach((c) => {
        const s = document.createElement("span");
        s.className = "spec-chip";
        s.textContent = c;
        pillRow.appendChild(s);
      });
      card.appendChild(pillRow);

      const actRow = document.createElement("div");
      actRow.className = "brief-card-actions";
      const sketchBtn = document.createElement("button");
      sketchBtn.type = "button";
      sketchBtn.className = "btn btn-primary btn-xs";
      sketchBtn.textContent = (suggestedAction && suggestedAction.label) || "Sketch Concept Mockup";
      sketchBtn.addEventListener("click", () => {
        if (!state.busy) executeAssistantTool("generate_concept_mockup", { stage: "source" }, "Sketch concept mockup");
      });
      const buildBtn = document.createElement("button");
      buildBtn.type = "button";
      buildBtn.className = "btn btn-secondary btn-xs";
      buildBtn.textContent = "One-Shot Full Build";
      buildBtn.addEventListener("click", () => {
        if (!state.busy) executeAssistantTool("build_and_validate_shadowbox", { stage: "build" }, "One-shot build");
      });
      const ctrlBtn = document.createElement("button");
      ctrlBtn.type = "button";
      ctrlBtn.className = "btn btn-ghost btn-xs";
      ctrlBtn.textContent = "Customize Palette / Spec";
      ctrlBtn.addEventListener("click", () => openControlsDrawer(true));
      actRow.appendChild(sketchBtn);
      actRow.appendChild(buildBtn);
      actRow.appendChild(ctrlBtn);
      card.appendChild(actRow);
      row.appendChild(card);
    }

    if (readiness) {
      const rc = document.createElement("div");
      rc.className = "brief-pill-card";
      const sevDefects = getSevereDefects(readiness);
      if (sevDefects.length) {
        rc.appendChild(buildChatSevereAlertEl(sevDefects));
      }
      const badges = document.createElement("div");
      badges.className = "trust-badges-row";
      if (sevDefects.length) {
        const blk = document.createElement("span");
        blk.className = "trust-badge trust-badge--fail";
        blk.textContent = `Blocked · ${sevDefects.length} Severe`;
        badges.appendChild(blk);
      }
      [
        { t: `QA ${readiness.qa_score}`, pass: readiness.qa_overall === "PASS" && !sevDefects.length },
        { t: readiness.wasm_pass ? "WASM 1:1 Scale ✓" : "WASM Pending", pass: Boolean(readiness.wasm_pass) },
        { t: `${readiness.layers} Layers · ${readiness.mats} Mats`, pass: false },
        { t: `~${readiness.est_cut_min} min cut`, pass: false },
        { t: readiness.cut_only ? "Cut-Only (No Pen Swap)" : `${readiness.pen_layers} Pen Layer(s)`, pass: readiness.cut_only },
      ].forEach((b) => {
        const sp = document.createElement("span");
        sp.className = `trust-badge${b.pass ? " trust-badge--pass" : ""}`;
        sp.textContent = b.t;
        badges.appendChild(sp);
      });
      if (readiness.virtual_cricut_vm && typeof readiness.virtual_cricut_vm === "object") {
        const vmSpan = document.createElement("span");
        vmSpan.className = "trust-badge";
        vmSpan.dataset.vmPill = "readiness";
        applyVirtualCricutTrustBadge(vmSpan, readiness.virtual_cricut_vm);
        badges.appendChild(vmSpan);
      }
      rc.appendChild(badges);
      if (
        readiness.virtual_cricut_vm &&
        Array.isArray(readiness.virtual_cricut_vm.top_findings) &&
        readiness.virtual_cricut_vm.top_findings.length
      ) {
        const vmNotes = document.createElement("div");
        vmNotes.className = "field-hint";
        vmNotes.textContent = readiness.virtual_cricut_vm.top_findings
          .slice(0, 3)
          .map((f) => `[${f.severity || "INFO"}] ${f.layer_id ? `${f.layer_id}: ` : ""}${f.message || f.code || ""}`)
          .join("  ·  ");
        rc.appendChild(vmNotes);
      }
      const act = document.createElement("div");
      act.className = "mockup-card-actions";
      if (sevDefects.length) {
        const fixBtn = document.createElement("button");
        fixBtn.type = "button";
        fixBtn.className = "btn btn-severe btn-xs";
        fixBtn.textContent = "Auto-Fix & Re-stage";
        fixBtn.addEventListener("click", () => handleAutoFixSevere());
        act.appendChild(fixBtn);
      }
      const expBtn = document.createElement("button");
      expBtn.type = "button";
      expBtn.className = sevDefects.length ? "btn btn-secondary btn-xs" : "btn btn-primary btn-xs";
      expBtn.textContent = "Open Cricut Export";
      expBtn.addEventListener("click", () => switchPreviewTab("export"));
      act.appendChild(expBtn);
      rc.appendChild(act);
      row.appendChild(rc);
    }

    if (quickReplies) appendQuickReplies(row, quickReplies);
    els.chatMessages.appendChild(row);
    state.chatHistory.push({ role: "assistant", content: text });
    scrollChatToBottom();
    return row;
  }

  function appendStageMockupCard(stage, project, { summary = "", quickReplies = null, traceSnapshot = null } = {}) {
    hideWelcome();
    if (!els.chatMessages || !project) return;
    const files = project.files || {};
    const ver = project.version || 1;
    const row = document.createElement("div");
    row.className = "msg-row msg-row--assistant";

    const resolvedTrace = traceSnapshot || consumeActiveTraceSnapshot(project);
    const traceEl = buildThinkingTraceDisclosureEl(resolvedTrace);
    if (traceEl) {
      row.appendChild(traceEl);
    }

    if (summary) {
      const bubble = document.createElement("div");
      bubble.className = "msg-bubble msg-bubble--assistant";
      renderFormattedProse(bubble, summary);
      row.appendChild(bubble);
      state.chatHistory.push({ role: "assistant", content: summary });
    }

    const card = document.createElement("div");
    card.className = "mockup-card";
    const cachedRdForCard = state.readinessCache[readinessCacheKey(project.project_id, ver)] || null;
    const builtSevereDefects = stage === "built" ? getSevereDefects(project, cachedRdForCard) : [];
    const builtBlocked = stage === "built" && (builtSevereDefects.length > 0 || project.ready_to_cut === false);

    // Card header
    const head = document.createElement("div");
    head.className = "mockup-card-head";
    const titleWrap = document.createElement("div");
    titleWrap.className = "mockup-card-title";
    const badge = document.createElement("span");
    const titleTxt = document.createElement("span");
    if (stage === "source") {
      badge.className = "mockup-badge mockup-badge--concept";
      badge.textContent = "Concept Mockup";
      titleTxt.textContent = `${formatProjectTitle(project, 34)} · v${ver}`;
      titleTxt.title = `${project.project_id} · v${ver}`;
    } else if (stage === "adapted") {
      badge.className = "mockup-badge mockup-badge--adapted";
      badge.textContent = "Flat Cardstock Plan";
      titleTxt.textContent = `${(project.swatches || []).length || "?"} planned planes`;
    } else {
      if (builtSevereDefects.length > 0) {
        badge.className = "mockup-badge mockup-badge--blocked";
        badge.textContent = `Blocked · ${builtSevereDefects.length} Severe`;
      } else if (project.qa_overall === "PASS" && project.ready_to_cut !== false) {
        badge.className = "mockup-badge mockup-badge--built";
        badge.textContent = `Cut-Ready · ${project.qa_score}`;
      } else {
        badge.className = "mockup-badge mockup-badge--blocked";
        badge.textContent = `Blocked · ${project.qa_score || "CHECK"}`;
      }
      titleTxt.textContent = `${project.layers || 0} layers · ~${project.est_cut_min || 0} min`;
    }
    titleWrap.appendChild(badge);
    titleWrap.appendChild(titleTxt);
    head.appendChild(titleWrap);

    const focusBtn = document.createElement("button");
    focusBtn.type = "button";
    focusBtn.className = "btn btn-ghost btn-xs";
    focusBtn.textContent = "Inspect →";
    focusBtn.addEventListener("click", () => {
      switchPreviewTab("25d");
      if (stage === "source") focusStageArtifact("source_img", false);
      else if (stage === "adapted") focusStageArtifact("adapted_img", true);
      else focusStageArtifact("preview_25d", false);
    });
    head.appendChild(focusBtn);
    card.appendChild(head);

    // Media area
    if (stage === "source" && files.source_img) {
      const img = document.createElement("img");
      img.className = "mockup-media-single";
      applyMediaUrl(img, withCacheBust(files.source_img, ver));
      img.alt = "Concept artwork mockup";
      img.addEventListener("click", () => {
        switchPreviewTab("25d");
        focusStageArtifact("source_img", false);
      });
      card.appendChild(img);
    } else if (stage === "adapted" && files.adapted_img) {
      if (files.source_img) {
        const pair = document.createElement("div");
        pair.className = "mockup-media-pair";
        const f1 = document.createElement("figure");
        const i1 = document.createElement("img");
        applyMediaUrl(i1, withCacheBust(files.source_img, ver));
        i1.alt = "Concept artwork";
        const c1 = document.createElement("figcaption");
        c1.textContent = "Concept";
        f1.appendChild(i1);
        f1.appendChild(c1);
        f1.addEventListener("click", () => {
          switchPreviewTab("25d");
          focusStageArtifact("adapted_img", true);
        });
        const f2 = document.createElement("figure");
        const i2 = document.createElement("img");
        applyMediaUrl(i2, withCacheBust(files.adapted_img, ver));
        i2.alt = "Flat cardstock translation";
        const c2 = document.createElement("figcaption");
        c2.textContent = "Flat Cardstock";
        f2.appendChild(i2);
        f2.appendChild(c2);
        f2.addEventListener("click", () => {
          switchPreviewTab("25d");
          focusStageArtifact("adapted_img", true);
        });
        pair.appendChild(f1);
        pair.appendChild(f2);
        card.appendChild(pair);
      } else {
        const img = document.createElement("img");
        img.className = "mockup-media-single";
        applyMediaUrl(img, withCacheBust(files.adapted_img, ver));
        img.alt = "Flat cardstock plan";
        card.appendChild(img);
      }
    } else if (files.preview_25d) {
      const img = document.createElement("img");
      img.className = "mockup-media-single";
      applyMediaUrl(img, withCacheBust(files.preview_25d, ver));
      img.alt = "2.5D layered cardstock shadow box preview";
      img.addEventListener("click", () => {
        switchPreviewTab("25d");
        focusStageArtifact("preview_25d", false);
      });
      card.appendChild(img);
    }

    // Body: Hero Objects / Swatches / Trust Badges / CTAs
    const body = document.createElement("div");
    body.className = "mockup-card-body";

    const cardHeroes = (Array.isArray(project.hero_objects) && project.hero_objects.length ? project.hero_objects : state.heroObjects) || [];
    if ((stage === "source" || stage === "adapted") && cardHeroes.length) {
      const hRow = document.createElement("div");
      hRow.className = "mockup-hero-strip";
      cardHeroes.forEach((hName) => {
        const hp = document.createElement("span");
        hp.className = "hero-obj-pill";
        hp.textContent = `✓ ${hName}`;
        hRow.appendChild(hp);
      });
      body.appendChild(hRow);
    }

    if (stage === "adapted" && Array.isArray(project.swatches) && project.swatches.length) {
      const swStrip = document.createElement("div");
      swStrip.className = "mockup-swatch-strip";
      project.swatches.forEach((sw) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "inline-swatch-btn";
        btn.title = `Click to customize L${String(sw.layer_idx).padStart(2, "0")} ${sw.swatch_name} (${sw.swatch_hex})`;
        const dot = document.createElement("span");
        dot.className = "inline-swatch-dot";
        if (dot.style) dot.style.background = sw.swatch_hex;
        const txt = document.createElement("span");
        txt.textContent = `L${sw.layer_idx} ${sw.swatch_name}`;
        btn.appendChild(dot);
        btn.appendChild(txt);
        btn.addEventListener("click", () => {
          switchPreviewTab("bom");
          state.activeSwapLayerIdx = Number(sw.layer_idx);
          renderSwatchesList(state.currentProject);
        });
        swStrip.appendChild(btn);
      });
      body.appendChild(swStrip);
    }

    if (stage === "built") {
      if (builtSevereDefects.length > 0) {
        body.appendChild(buildChatSevereAlertEl(builtSevereDefects));
      }
      const trust = document.createElement("div");
      trust.className = "trust-badges-row";
      const badges = [];
      if (builtSevereDefects.length > 0) {
        badges.push({ label: `Blocked · ${builtSevereDefects.length} Severe`, status: "fail" });
      }
      badges.push(
        { label: `QA ${project.qa_score || "—"}`, status: project.qa_overall === "PASS" && !builtBlocked ? "pass" : builtBlocked ? "warn" : "fail" },
        { label: project.wasm_pass ? "WASM 0.000 mm ✓" : "WASM Check", status: project.wasm_pass ? "pass" : "muted" },
        { label: project.pen_layers > 0 ? `${project.pen_layers} Joy Pen` : "Cut-Only", status: project.pen_layers === 0 ? "pass" : "muted" },
        { label: `${project.mats || 0} Mats · ${project.svg_kb || 0} KB`, status: "muted" }
      );
      const pa = project.perceptual_audit;
      if (pa && typeof pa === "object") {
        if (pa.aesthetic_score != null) {
          badges.push({ label: `Aesthetic ${Number(pa.aesthetic_score).toFixed(1)}/10`, status: Number(pa.aesthetic_score) >= 7.5 ? "pass" : "fail" });
        }
        if (pa.blind_eye_score != null) {
          badges.push({ label: `Blind-Eye ${Number(pa.blind_eye_score).toFixed(1)}/10`, status: Number(pa.blind_eye_score) >= 7.5 ? "pass" : "fail" });
        }
      }
      badges.forEach((b) => {
        const s = document.createElement("span");
        const mod = b.status === "pass" ? " trust-badge--pass" : b.status === "warn" ? " trust-badge--warn" : b.status === "fail" ? " trust-badge--fail" : "";
        s.className = `trust-badge${mod}`;
        s.textContent = b.label;
        trust.appendChild(s);
      });
      const cachedReadiness = state.readinessCache[readinessCacheKey(project.project_id, ver)];
      const vmSummary = project.virtual_cricut_vm || (cachedReadiness && cachedReadiness.virtual_cricut_vm) || null;
      const vmPill = document.createElement("span");
      vmPill.className = "trust-badge";
      vmPill.dataset.vmPillProject = String(project.project_id || "");
      vmPill.dataset.vmPillVersion = String(ver);
      applyVirtualCricutTrustBadge(vmPill, vmSummary, "Virtual Cricut: Checking…");
      trust.appendChild(vmPill);
      state.vmChatBadgeEls.push({ projectId: project.project_id, version: ver, el: vmPill });
      body.appendChild(trust);
    }

    const actions = document.createElement("div");
    actions.className = "mockup-card-actions";
    if (stage === "source") {
      const adaptBtn = document.createElement("button");
      adaptBtn.type = "button";
      adaptBtn.className = "btn btn-primary btn-xs";
      adaptBtn.textContent = "Translate to Flat Cardstock →";
      adaptBtn.addEventListener("click", () => {
        if (!state.busy) executeAssistantTool("adapt_to_cardstock_plan", { stage: "adapted" }, "Translate to flat cardstock layers");
      });
      const buildNowBtn = document.createElement("button");
      buildNowBtn.type = "button";
      buildNowBtn.className = "btn btn-secondary btn-xs";
      buildNowBtn.textContent = "Build Cut-Ready Now";
      buildNowBtn.addEventListener("click", () => {
        if (!state.busy) executeAssistantTool("build_and_validate_shadowbox", { stage: "build" }, "Build cut-ready shadow box");
      });
      actions.appendChild(adaptBtn);
      actions.appendChild(buildNowBtn);
    } else if (stage === "adapted") {
      const buildBtn = document.createElement("button");
      buildBtn.type = "button";
      buildBtn.className = "btn btn-primary btn-xs";
      buildBtn.textContent = "Build Physical Cut Layers & Validate →";
      buildBtn.addEventListener("click", () => {
        if (!state.busy) executeAssistantTool("build_and_validate_shadowbox", { stage: "build" }, "Build physical cut layers");
      });
      const swapBtn = document.createElement("button");
      swapBtn.type = "button";
      swapBtn.className = "btn btn-secondary btn-xs";
      swapBtn.textContent = "Swap Paper Colors";
      swapBtn.addEventListener("click", () => switchPreviewTab("bom"));
      actions.appendChild(buildBtn);
      actions.appendChild(swapBtn);
    } else {
      if (builtSevereDefects.length > 0) {
        const fixBtn = document.createElement("button");
        fixBtn.type = "button";
        fixBtn.className = "btn btn-severe btn-xs";
        fixBtn.textContent = "Auto-Fix & Re-stage";
        fixBtn.addEventListener("click", () => handleAutoFixSevere());
        actions.appendChild(fixBtn);
      }
      if (files.bundle_zip) {
        const dl = document.createElement("a");
        dl.className = builtSevereDefects.length > 0 ? "btn btn-secondary btn-xs" : "btn btn-primary btn-xs";
        dl.href = withDownloadParam(withCacheBust(files.bundle_zip, ver));
        dl.textContent = builtSevereDefects.length > 0 ? "Download ZIP (Inspection Only)" : "Download Bundle (ZIP)";
        actions.appendChild(dl);
      }
      const btn3d = document.createElement("button");
      btn3d.type = "button";
      btn3d.className = "btn btn-secondary btn-xs";
      btn3d.textContent = "Inspect 3D Stack";
      btn3d.addEventListener("click", () => switchPreviewTab("3d"));
      const btnBp = document.createElement("button");
      btnBp.type = "button";
      btnBp.className = "btn btn-secondary btn-xs";
      btnBp.textContent = "Foam Guide";
      btnBp.addEventListener("click", () => switchPreviewTab("blueprint"));
      const btnDs = document.createElement("button");
      btnDs.type = "button";
      btnDs.className = "btn btn-outline-accent btn-xs";
      btnDs.textContent = "Send to Design Space (Dry-Run)";
      if (builtSevereDefects.length > 0) {
        btnDs.disabled = true;
        btnDs.title = CRICUT_SEND_BLOCKED_TOOLTIP;
      } else {
        btnDs.addEventListener("click", () => {
          switchPreviewTab("export");
          handleCricutSend();
        });
      }
      actions.appendChild(btn3d);
      actions.appendChild(btnBp);
      actions.appendChild(btnDs);
    }

    body.appendChild(actions);
    card.appendChild(body);
    row.appendChild(card);

    if (quickReplies) appendQuickReplies(row, quickReplies);
    els.chatMessages.appendChild(row);
    scrollChatToBottom();
  }

  /* ------------------------------------------------------------------
   * Assistant Turn + Studio Tool Execution
   * ------------------------------------------------------------------ */

  async function handleChatSend(rawMessage, explicitRegions = null) {
    const message = String(rawMessage != null ? rawMessage : (els.chatInput ? els.chatInput.value : "")).trim();
    const activeRegions = Array.isArray(explicitRegions)
      ? explicitRegions
      : instruments && typeof instruments.getActiveRegionAnnotations === "function"
        ? instruments.getActiveRegionAnnotations()
        : [];
    const fallbackRegMsg =
      !message && activeRegions.length
        ? activeRegions
            .map((r) => `Region #${r.id} (${r.label}): ${r.comment || "refine highlighted area"}`)
            .join("; ")
        : "";
    const effectiveMessage = message || fallbackRegMsg;
    if (!effectiveMessage) return;
    if (state.busy) {
      enqueueUserMessage(effectiveMessage, activeRegions);
      if (els.chatInput && rawMessage == null) {
        els.chatInput.value = "";
        autoResizeChatInput();
      }
      return;
    }
    if (els.chatInput && rawMessage == null) {
      els.chatInput.value = "";
      autoResizeChatInput();
    }

    appendUserMessage(effectiveMessage);
    setBusy(
      true,
      activeRegions.length ? "VIBECUT // Applying Nano Banana spatial callouts…" : "VIBECUT // Analyzing relief brief…",
      activeRegions.length ? `${activeRegions.length} spatial region callout(s) pinned` : "Consulting VibeCut 1:1 peel & Joy Xtra blade physics"
    );
    upsertTraceStage("brief", "Brief", "active");
    if (activeRegions.length) {
      recordTraceStep("Reticle", `Pinned ${activeRegions.length} spatial Nano Banana callout(s)`);
    }

    const seq = ++state.requestSeq;
    const turnController = typeof AbortController === "function" ? new AbortController() : null;
    state.chatTurnAbortController = turnController;
    const apiKey = (els.geminiKeyInput && els.geminiKeyInput.value.trim()) || null;
    try {
      const turnBody = {
        message: effectiveMessage,
        project_id: state.currentProject ? state.currentProject.project_id : null,
        draft_spec: state.draftSpec,
        history: state.chatHistory.slice(-8),
        sample_id: state.selectedSampleId,
        api_key: apiKey,
        dirty_controls: Array.from(state.dirtyControls),
        revealed_controls: Array.from(state.revealedControls),
      };
      if (activeRegions.length) {
        turnBody.region_annotations = activeRegions;
      }
      const resp = await apiFetch("/api/chat/turn", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        ...(turnController ? { signal: turnController.signal } : {}),
        body: JSON.stringify(turnBody),
      });
      if (state.chatTurnAbortController === turnController) state.chatTurnAbortController = null;
      if (seq !== state.requestSeq) return;

      upsertTraceStage("brief", "Brief", "done");
      const routerLabel = resp.used_llm ? `Director (${resp.model_used})` : "Brief Router";
      if (resp.draft_spec) {
        state.draftSpec = { ...state.draftSpec, ...resp.draft_spec };
        if (typeof resp.palette_locked === "boolean") {
          state.draftSpec.palette_locked = resp.palette_locked;
        }
        if (Object.prototype.hasOwnProperty.call(resp, "palette_finishes")) {
          state.draftSpec.palette_finishes = normalizePaletteFinishesMap(resp.palette_finishes);
        }
        syncControlsFromDraftSpec(state.draftSpec);
        recordTraceStep(routerLabel, `Synced spec: ${formatBriefLine(state.draftSpec)}`);
      }
      if (state.draftSpec.palette_locked && Array.isArray(state.draftSpec.custom_palette) && state.draftSpec.custom_palette.length) {
        recordTraceStep("Palette", `Strict color lock enabled (${state.draftSpec.custom_palette.length} owned swatches)`);
      }
      if (!state.currentProject) {
        state.dirtyControls.clear();
      }
      if (Array.isArray(resp.hero_objects) && resp.hero_objects.length) {
        state.heroObjects = resp.hero_objects;
        recordTraceStep("Heroes", `Guaranteed hero motifs: ${resp.hero_objects.slice(0, 5).join(", ")}`);
      }
      if (Array.isArray(resp.revealed_controls) && resp.revealed_controls.length) {
        revealControls(resp.revealed_controls);
        recordTraceStep("Controls", `Surfaced controls: ${resp.revealed_controls.join(", ")}`);
      }

      const tc = resp.tool_call || { tool: "none", auto_run: false, args: {} };
      if (tc.auto_run && tc.tool && tc.tool !== "none" && tc.tool !== "inspect_cut_readiness") {
        recordTraceStep(routerLabel, `Auto-dispatching procedure: ${tc.tool}`);
        appendAssistantMessage(resp.assistant_message, {
          meta: resp.used_llm ? `VIBECUT DIRECTOR · ${resp.model_used}` : "VIBECUT // DIRECTOR",
        });
        const mergedToolArgs = { ...(tc.args || {}) };
        if (activeRegions.length && !mergedToolArgs.region_annotations) {
          mergedToolArgs.region_annotations = activeRegions;
        }
        const completedOk = await executeAssistantTool(tc.tool, mergedToolArgs, effectiveMessage, tc.label);
        if (completedOk && activeRegions.length && instruments && typeof instruments.clearRegionAnnotations === "function") {
          instruments.clearRegionAnnotations();
        }
      } else {
        recordTraceStep(routerLabel, tc.tool && tc.tool !== "none" ? `Completed ${tc.tool}` : "Clarifying craft intent before generating geometry");
        const completedTrace = consumeActiveTraceSnapshot();
        setBusy(false);
        if (resp.readiness && state.currentProject) {
          const rk = readinessCacheKey(state.currentProject.project_id, state.currentProject.version || 1);
          state.readinessCache[rk] = resp.readiness;
          if (resp.readiness.virtual_cricut_vm) {
            syncVirtualCricutUiForProject(
              state.currentProject.project_id,
              state.currentProject.version || 1,
              resp.readiness.virtual_cricut_vm
            );
          }
          if (Array.isArray(resp.readiness.severe_defects)) {
            state.currentProject.severe_defects = resp.readiness.severe_defects;
            state.currentProject.severe_defect_count = resp.readiness.severe_defects.length;
          }
          if (typeof resp.readiness.ready_to_cut === "boolean") {
            state.currentProject.ready_to_cut = resp.readiness.ready_to_cut;
          }
          syncSevereBlockerUi(state.currentProject, resp.readiness);
        }
        const chips =
          Array.isArray(resp.suggested_questions) && resp.suggested_questions.length
            ? resp.suggested_questions
            : resp.quick_replies;
        appendAssistantMessage(resp.assistant_message, {
          meta: resp.used_llm ? `VIBECUT DIRECTOR · ${resp.model_used}` : "VIBECUT // DIRECTOR",
          briefSpec: null,
          suggestedAction: resp.suggested_action,
          quickReplies: chips,
          readiness: resp.readiness || null,
          traceSnapshot: completedTrace,
        });
        syncWorkspaceLayout();
      }
    } catch (err) {
      if (state.chatTurnAbortController === turnController) state.chatTurnAbortController = null;
      if (seq !== state.requestSeq || (err && err.name === "AbortError")) return;
      const errTrace = consumeActiveTraceSnapshot();
      setBusy(false);
      showToast(err.message || "Chat turn failed.", "error");
      appendAssistantMessage(`Hit a snag: ${err.message || "could not reach the studio API."}`, { traceSnapshot: errTrace });
    }
  }

  async function executeAssistantTool(toolName, args = {}, userNote = "", customLabel = "") {
    if (toolName === "inspect_cut_readiness") {
      if (!state.currentProject) {
        appendAssistantMessage("Build a shadow box first so I can run the 10-point Cricut Joy Xtra readiness inspection.");
        return;
      }
      setBusy(true, "Checking Cricut Joy Xtra cut physics…", "Inspecting QA checks & Design Space bridge");
      const seq = ++state.requestSeq;
      try {
        const rep = await apiFetch(`/api/projects/${encodeURIComponent(state.currentProject.project_id)}/readiness`);
        if (seq !== state.requestSeq) return;
        setBusy(false);
        if (rep && state.currentProject) {
          const rk = readinessCacheKey(state.currentProject.project_id, state.currentProject.version || 1);
          state.readinessCache[rk] = rep;
          if (rep.virtual_cricut_vm) {
            syncVirtualCricutUiForProject(
              state.currentProject.project_id,
              state.currentProject.version || 1,
              rep.virtual_cricut_vm
            );
          }
          if (Array.isArray(rep.severe_defects)) {
            state.currentProject.severe_defects = rep.severe_defects;
            state.currentProject.severe_defect_count = rep.severe_defects.length;
          }
          if (typeof rep.ready_to_cut === "boolean") {
            state.currentProject.ready_to_cut = rep.ready_to_cut;
          }
          syncSevereBlockerUi(state.currentProject, rep);
        }
        const sevList = getSevereDefects(rep);
        const verdict = sevList.length
          ? `BLOCKED — ${sevList.length} severe defect${sevList.length === 1 ? "" : "s"} must be fixed before cutting.`
          : rep.ready_to_cut
            ? "Ready to cut on Cricut Joy Xtra."
            : "Needs review before cutting.";
        appendAssistantMessage(`Cut-readiness check complete: **${verdict}**`, {
          readiness: rep,
          quickReplies: [
            { label: "Open Cricut Export", message: "Open export" },
          ],
        });
      } catch (err) {
        if (seq !== state.requestSeq) return;
        setBusy(false);
        showToast(err.message || "Readiness check failed.", "error");
      }
      return;
    }

    const stageMap = {
      generate_concept_mockup: "source",
      adapt_to_cardstock_plan: "adapted",
      build_and_validate_shadowbox: "build",
      fast_edit_layers: "build",
      swap_layer_color: "build",
    };
    const stage = args.stage || stageMap[toolName] || "source";
    const defaultLabels = {
      source: "VIBECUT // Sketching concept mockup…",
      adapted: "VIBECUT // Translating into flat cardstock strata…",
      build: "VIBECUT // Compiling 1:1 cut paths & verifying Joy Xtra physics…",
    };
    setBusy(true, customLabel || defaultLabels[stage] || "VIBECUT // Compiling…", formatBriefLine(state.draftSpec));

    const seq = ++state.requestSeq;
    const apiKey = (els.geminiKeyInput && els.geminiKeyInput.value.trim()) || null;
    const payload = {
      stage,
      project_id: state.currentProject ? state.currentProject.project_id : null,
      spec: state.draftSpec,
      size_preset: state.draftSpec.size_preset || sizePresetFromDims(state.draftSpec.w_mm, state.draftSpec.h_mm),
      sample_id: args.sample_id || state.selectedSampleId || null,
      refinement_notes: args.refinement_notes || (stage === "source" && state.currentProject ? userNote : ""),
      iterative_notes: args.iterative_notes || (stage === "adapted" ? userNote : ""),
      edit_prompt: args.edit_prompt || (toolName === "fast_edit_layers" ? userNote : ""),
      layer_color_overrides: args.layer_color_overrides || null,
      clear_layer_color_overrides: Boolean(args.clear_layer_color_overrides),
      api_key: apiKey,
      force_regenerate: Boolean(args.force_regenerate),
    };
    if (Array.isArray(args.region_annotations) && args.region_annotations.length) {
      payload.region_annotations = args.region_annotations;
    }

    try {
      const done = await streamSseRequest(
        "/api/projects/stage/stream",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        },
        { onEvent: handleStreamActivityEvent }
      );
      if (seq !== state.requestSeq) return false;
      const proj = done.project || done.bundle;
      const stageTrace = consumeActiveTraceSnapshot(proj);
      setBusy(false);

      if (Array.isArray(done.hero_objects)) {
        state.heroObjects = done.hero_objects;
      }
      if (proj) {
        renderProject(proj, { autoFocusStage: done.stage || stage });
        appendStageMockupCard(done.stage || inferProjectStage(proj), proj, {
          summary: done.assistant_summary || "",
          quickReplies: done.quick_replies || null,
          traceSnapshot: stageTrace,
        });
        loadProjects();
      }
      return true;
    } catch (err) {
      if (seq !== state.requestSeq) return false;
      setBusy(false);
      if (err && err.name === "AbortError") {
        showToast("Cancelled in-progress studio job.", "info");
        return false;
      }
      if (err && err.payload && Array.isArray(err.payload.severe_defects) && err.payload.severe_defects.length) {
        const failedBundle = err.payload.project || err.payload.bundle;
        if (failedBundle) {
          failedBundle.severe_defects = err.payload.severe_defects;
          failedBundle.ready_to_cut = false;
          renderProject(failedBundle, { autoFocusStage: "preview_25d" });
          appendStageMockupCard("built", failedBundle, {
            summary: `Blocked from cutting: ${err.payload.severe_defects.length} severe defect(s) detected.`,
          });
          loadProjects();
        } else {
          renderSevereBlockerBanner(err.payload.severe_defects);
          appendAssistantMessage(`Blocked from cutting due to severe defects: ${err.message || "please fix and re-stage."}`);
        }
        showToast(err.message || "Blocked by severe craft defects.", "error");
        return;
      }
      showToast(err.message || "Studio procedure failed.", "error");
      appendAssistantMessage(`Couldn't finish that step: ${err.message || "unexpected error."}`);
    }
  }

  async function handleChatImageUpload(file) {
    if (!file) return;
    if (!ALLOWED_UPLOAD_MIMES.has(file.type) && !ALLOWED_UPLOAD_EXT_RE.test(file.name || "")) {
      showToast("Please upload a PNG, JPEG, or WebP illustration.", "error");
      return;
    }
    const localUrl = typeof URL !== "undefined" && typeof URL.createObjectURL === "function" ? URL.createObjectURL(file) : null;
    appendUserMessage(`Uploaded ${file.name}`, localUrl);
    setBusy(true, "Importing your artwork into the atelier…", file.name);

    const fd = new FormData();
    fd.append("file", file);
    fd.append("prompt", state.draftSpec.prompt || `Layered cardstock shadow box based on ${file.name}`);
    fd.append("spec_json", JSON.stringify(state.draftSpec));

    const seq = ++state.requestSeq;
    try {
      const res = await apiFetch("/api/chat/upload", { method: "POST", body: fd });
      if (seq !== state.requestSeq) return;
      setBusy(false);
      if (res.draft_spec) {
        state.draftSpec = { ...state.draftSpec, ...res.draft_spec };
        syncControlsFromDraftSpec(state.draftSpec);
      }
      if (Array.isArray(res.hero_objects)) {
        state.heroObjects = res.hero_objects;
      }
      if (Array.isArray(res.revealed_controls)) {
        revealControls(res.revealed_controls);
      }
      if (res.project) {
        renderProject(res.project, { autoFocusStage: "source" });
        appendStageMockupCard("source", res.project, {
          summary: res.assistant_summary,
          quickReplies: res.quick_replies,
        });
        loadProjects();
      }
    } catch (err) {
      if (seq !== state.requestSeq) return;
      setBusy(false);
      showToast(err.message || "Upload failed.", "error");
    }
  }

  /* ------------------------------------------------------------------
   * Visual Workbench Rendering (Right Pane)
   * ------------------------------------------------------------------ */

  function syncLightTableHeader(proj = state.currentProject) {
    if (!proj) {
      if (els.projectIdLabel) {
        els.projectIdLabel.textContent = "01 // 1:1 CALIBRATED LIGHT TABLE";
        els.projectIdLabel.title = "";
      }
      if (els.stageSubtitle) {
        els.stageSubtitle.textContent = "1:1 Joy Xtra optical mat · 6-strata 3D specimen · spatial Nano Banana reticle";
      }
      return;
    }
    const compareActive = state.activePreviewTab === "25d" && state.compareSplitMode;
    if (compareActive) {
      if (els.projectIdLabel) {
        els.projectIdLabel.textContent = "Concept vs. Flat Cardstock";
        els.projectIdLabel.title = proj.project_id || "";
      }
      if (els.stageSubtitle) {
        els.stageSubtitle.textContent = "Compare concept intent against flat cardstock layers";
      }
    } else {
      if (els.projectIdLabel) {
        els.projectIdLabel.textContent = formatProjectTitle(proj, 44);
        els.projectIdLabel.title = `${proj.project_id} (v${proj.version || 1})`;
      }
      if (els.stageSubtitle) {
        els.stageSubtitle.textContent = formatBriefLine(state.draftSpec);
      }
    }
  }

  function switchPreviewTab(tabId) {
    state.activePreviewTab = tabId;
    $$("[data-preview-tab]").forEach((btn) => {
      const active = btn.dataset && btn.dataset.previewTab === tabId;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    ["25d", "3d", "bom", "blueprint", "export"].forEach((id) => {
      const panel = $(`preview-panel-${id}`);
      if (panel) {
        panel.classList.toggle("active", id === tabId);
        panel.classList.toggle("hidden", id !== tabId);
      }
    });
    syncLightTableHeader(state.currentProject);
    if (tabId === "export") {
      refreshCricutStatus();
      if (state.currentProject && inferProjectStage(state.currentProject) === "built") {
        loadProjectReadiness(state.currentProject, state.renderNonce);
      } else {
        renderExportVmPreflight(null, "Virtual Cricut: Pending");
      }
    }
    if (instruments && typeof instruments.onTabSwitched === "function") {
      instruments.onTabSwitched(tabId);
    }
  }

  function focusStageArtifact(artifactKey, splitCompare = false) {
    const proj = state.currentProject;
    if (!proj) return;
    const files = proj.files || {};
    const ver = proj.version || 1;
    state.focusedArtifactKey = artifactKey;
    state.compareSplitMode = Boolean(splitCompare && files.source_img && files.adapted_img);

    const metaMap = {
      source_img: { title: "Concept Artwork Mockup", caption: "Source composition — feedback here refines the artwork" },
      adapted_img: { title: "Flat Cardstock Translation", caption: "Unshaded matte paper planes with frozen source concept" },
      preview_25d: { title: "2.5D Shadow Box Preview", caption: "Physical layered elevation with cast paper shadows" },
      layer_contact_sheet: { title: "Individual Cut Layers", caption: "Every cardstock mat sheet laid out back-to-front" },
    };
    const meta = metaMap[artifactKey] || metaMap.preview_25d;
    if (state.compareSplitMode) {
      if (els.stageArtifactTitle) els.stageArtifactTitle.textContent = "Concept vs. Flat Cardstock";
      if (els.stageArtifactCaption) els.stageArtifactCaption.textContent = "Compare concept intent against flat cardstock layers";
    } else {
      if (els.stageArtifactTitle) els.stageArtifactTitle.textContent = meta.title;
      if (els.stageArtifactCaption) els.stageArtifactCaption.textContent = meta.caption;
    }
    syncLightTableHeader(proj);

    const canCompare = Boolean(files.source_img && files.adapted_img);
    if (els.compareSplitBtn) {
      els.compareSplitBtn.classList.toggle("hidden", !canCompare);
      els.compareSplitBtn.setAttribute("aria-pressed", state.compareSplitMode ? "true" : "false");
      els.compareSplitBtn.textContent = state.compareSplitMode ? "Single View" : "Side-by-Side";
    }

    const activeUrl = files[artifactKey] ? withCacheBust(files[artifactKey], ver) : "";
    if (els.openArtifactFullLink) {
      els.openArtifactFullLink.classList.toggle("hidden", !activeUrl);
      els.openArtifactFullLink.href = activeUrl || "#";
    }

    if (state.compareSplitMode) {
      if (els.stageSingleWrap) els.stageSingleWrap.classList.add("hidden");
      if (els.stageCompareWrap) els.stageCompareWrap.classList.remove("hidden");
      if (els.previewSourceImg) applyMediaUrl(els.previewSourceImg, withCacheBust(files.source_img, ver));
      if (els.previewAdaptedImg) applyMediaUrl(els.previewAdaptedImg, withCacheBust(files.adapted_img, ver));
    } else {
      if (els.stageCompareWrap) els.stageCompareWrap.classList.add("hidden");
      if (els.stageSingleWrap) els.stageSingleWrap.classList.remove("hidden");
      if (els.preview25dImg && activeUrl) applyMediaUrl(els.preview25dImg, activeUrl);
    }

    // Adaptation notes strip when inspecting flat cardstock plan
    const plan = proj.adaptation_plan;
    const showPlanNotes = Boolean(plan && (artifactKey === "adapted_img" || state.compareSplitMode));
    if (els.stageAdaptationNotes) {
      els.stageAdaptationNotes.classList.toggle("hidden", !showPlanNotes);
      if (showPlanNotes) {
        if (els.adaptationEssenceText) {
          els.adaptationEssenceText.textContent = plan.subject_essence || plan.story_essence || plan.composition_strategy || "";
        }
        const rm = plan.realization_metrics || {};
        if (els.adaptationPurityBadge) {
          els.adaptationPurityBadge.textContent =
            rm.swatch_pure_12de_pct != null ? `${rm.swatch_pure_12de_pct}% Flat Swatch Purity` : `${(proj.swatches || []).length} Planes`;
        }
        if (els.adaptationPlannedSwatches) {
          els.adaptationPlannedSwatches.innerHTML = "";
          const specFin = normalizePaletteFinishesMap(proj.spec && proj.spec.palette_finishes) || {};
          (proj.swatches || []).forEach((sw) => {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "inline-swatch-btn";
            const dot = document.createElement("span");
            dot.className = "inline-swatch-dot";
            if (dot.style) dot.style.background = sw.swatch_hex;
            const swHex = normalizeHex(sw.swatch_hex) || sw.swatch_hex;
            const fin = normalizePaperFinish(sw.finish || specFin[swHex] || "matte");
            if (fin !== "matte") dot.classList.add(`swatch-chip-dot--${fin}`);
            const lbl = document.createElement("span");
            lbl.textContent = `L${sw.layer_idx} ${sw.swatch_name}`;
            btn.appendChild(dot);
            btn.appendChild(lbl);
            if (fin !== "matte" || (proj.spec && proj.spec.palette_locked)) {
              btn.appendChild(createFinishBadge(fin));
            }
            btn.addEventListener("click", () => {
              switchPreviewTab("bom");
              state.activeSwapLayerIdx = Number(sw.layer_idx);
              renderSwatchesList(state.currentProject);
            });
            els.adaptationPlannedSwatches.appendChild(btn);
          });
        }
      }
    }

    renderArtifactFlipStrip(proj);
    if (instruments && typeof instruments.onArtifactFocused === "function") {
      instruments.onArtifactFocused();
    }
  }

  function renderArtifactFlipStrip(proj) {
    if (!els.artifactFlipStrip) return;
    els.artifactFlipStrip.innerHTML = "";
    const files = (proj && proj.files) || {};
    const ver = (proj && proj.version) || 1;
    const slots = [
      { key: "source_img", label: "Concept Art" },
      { key: "adapted_img", label: "Cardstock Plan" },
      { key: "preview_25d", label: "2.5D Shadow Box" },
      { key: "layer_contact_sheet", label: "Layer Sheet" },
    ].filter((s) => Boolean(files[s.key]));

    slots.forEach((slot) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `artifact-thumb-btn${state.focusedArtifactKey === slot.key ? " active" : ""}`;
      const img = document.createElement("img");
      applyMediaUrl(img, withCacheBust(files[slot.key], ver));
      img.alt = slot.label;
      const span = document.createElement("span");
      span.textContent = slot.label;
      btn.appendChild(img);
      btn.appendChild(span);
      btn.addEventListener("click", () => focusStageArtifact(slot.key, slot.key === "adapted_img" && Boolean(files.source_img)));
      els.artifactFlipStrip.appendChild(btn);
    });
  }

  function renderProject(bundle, { autoFocusStage = null } = {}) {
    if (!bundle || typeof bundle !== "object" || Array.isArray(bundle)) return;
    const prevProjectId = state.currentProject ? state.currentProject.project_id : null;
    state.currentProject = bundle;
    state.renderNonce += 1;
    state.pendingLayerSwaps = {};
    state.activeSwapLayerIdx = null;

    const stage = inferProjectStage(bundle);
    const files = bundle.files && typeof bundle.files === "object" && !Array.isArray(bundle.files) ? bundle.files : {};
    const ver = finiteNum(bundle.version, 1, 1, 100000);
    const spec = bundle.spec && typeof bundle.spec === "object" && !Array.isArray(bundle.spec) ? bundle.spec : {};

    state.draftSpec = {
      ...defaultDraftSpec(),
      ...spec,
      w_mm: finiteNum(spec.w_mm, 127.0, 20.0, 400.0),
      h_mm: finiteNum(spec.h_mm, 177.8, 20.0, 400.0),
      max_layers: finiteNum(spec.max_layers, 10, 1, 32),
      size_preset: sizePresetFromDims(finiteNum(spec.w_mm, 127.0, 20.0, 400.0), finiteNum(spec.h_mm, 177.8, 20.0, 400.0)),
    };
    state.committedSpec = { ...state.draftSpec };
    state.dirtyControls.clear();
    if (Array.isArray(bundle.hero_objects)) {
      state.heroObjects = bundle.hero_objects;
    } else if (prevProjectId && prevProjectId !== bundle.project_id) {
      state.heroObjects = [];
    }
    if (prevProjectId !== bundle.project_id) {
      resetCricutReadinessChecklist();
      renderCricutLayerVerification(null);
      renderCricutRecommendedMaterial(null, null);
    }
    syncControlsFromDraftSpec(state.draftSpec);

    const humanTitle = formatProjectTitle(bundle, 44);
    const idTooltip = `${bundle.project_id} (v${ver})`;
    setSessionPill(`${formatProjectTitle(bundle, 32)} · v${ver}`, idTooltip);
    if (els.projectIdLabel) {
      els.projectIdLabel.textContent = humanTitle;
      els.projectIdLabel.title = idTooltip;
    }
    if (els.projectVersionBadge) {
      els.projectVersionBadge.textContent = `v${ver}`;
      els.projectVersionBadge.title = bundle.project_id || "";
      els.projectVersionBadge.classList.remove("hidden");
    }
    if (els.stageSubtitle) {
      els.stageSubtitle.textContent = formatBriefLine(state.draftSpec);
    }

    // Visual Stage visibility
    const hasVisual = Boolean(files.preview_25d || files.adapted_img || files.source_img);
    if (els.lightTableDraft) els.lightTableDraft.classList.toggle("hidden", hasVisual);
    if (els.visualArtifactStage) els.visualArtifactStage.classList.toggle("hidden", !hasVisual);
    if (hasVisual) {
      const targetKey =
        autoFocusStage === "source" && files.source_img
          ? "source_img"
          : autoFocusStage === "adapted" && files.adapted_img
            ? "adapted_img"
            : files.preview_25d
              ? "preview_25d"
              : files.adapted_img
                ? "adapted_img"
                : "source_img";
      focusStageArtifact(targetKey, targetKey === "adapted_img" && Boolean(files.source_img));
    }

    // 3D Stack Explorer
    const has3d = Boolean(files.explorer_html);
    if (els.empty3dHint) els.empty3dHint.classList.toggle("hidden", has3d);
    if (els.iframe3dWrap) els.iframe3dWrap.classList.toggle("hidden", !has3d);
    if (els.preview3dIframe && has3d) {
      load3dExplorerIntoIframe(els.preview3dIframe, withCacheBust(files.explorer_html, ver));
    }

    // Foam Blueprint
    const hasBp = Boolean(files.blueprint_png);
    const bpUrl = hasBp ? withCacheBust(files.blueprint_png, ver) : "";
    if (els.emptyBlueprintHint) els.emptyBlueprintHint.classList.toggle("hidden", hasBp);
    if (els.blueprintStageWrap) els.blueprintStageWrap.classList.toggle("hidden", !hasBp);
    if (els.blueprintMediaWrap) els.blueprintMediaWrap.classList.toggle("hidden", !hasBp);
    if (els.openBlueprintFullLink) {
      els.openBlueprintFullLink.classList.toggle("hidden", !hasBp);
      els.openBlueprintFullLink.href = bpUrl || "#";
    }
    if (els.previewBlueprintImg && hasBp) {
      applyMediaUrl(els.previewBlueprintImg, bpUrl);
    }

    // BOM Metrics
    if (els.bomLayers) els.bomLayers.textContent = bundle.layers ? safeStr(bundle.layers, "—") : "—";
    if (els.bomMats) els.bomMats.textContent = bundle.mats ? safeStr(bundle.mats, "—") : "—";
    if (els.bomCutTime) els.bomCutTime.textContent = bundle.est_cut_min ? `${safeStr(bundle.est_cut_min)} min` : "—";
    if (els.bomSvgKb) els.bomSvgKb.textContent = bundle.svg_kb ? `${safeStr(bundle.svg_kb)} KB` : "—";
    if (els.bomCost) {
      const costNum = Number(bundle.est_cost_usd);
      els.bomCost.textContent = Number.isFinite(costNum) && costNum > 0 ? `$${costNum.toFixed(2)}` : "—";
    }
    if (els.bomPenLayers) {
      els.bomPenLayers.textContent = Number(bundle.pen_layers) > 0 ? `${Number(bundle.pen_layers)} Pen` : "Cut-Only";
    }
    if (els.penLayerCount) els.penLayerCount.textContent = String(finiteNum(bundle.pen_layers, 0, 0, 99));

    renderSwatchesList(bundle);
    renderQaChecks(bundle);

    // Downloads & Export Buttons
    const setLink = (el, url) => {
      if (!el) return;
      const dlHref = url ? withDownloadParam(withCacheBust(url, ver)) : "#";
      if (dlHref && dlHref !== "#") {
        el.href = dlHref;
        el.classList.remove("disabled");
        el.setAttribute("aria-disabled", "false");
      } else {
        el.href = "#";
        el.classList.add("disabled");
        el.setAttribute("aria-disabled", "true");
      }
    };
    setLink(els.downloadZipBtn, files.bundle_zip);
    setLink(els.downloadSvgLink, files.cricut_svg);
    setLink(els.downloadBlueprintLink, files.blueprint_png);

    const hasSvg = Boolean(files.cricut_svg);
    if (els.cricutExportLocalBtn) els.cricutExportLocalBtn.disabled = !hasSvg;
    if (els.reconvertBtn) els.reconvertBtn.classList.toggle("hidden", !files.source_img);
    syncSevereBlockerUi(bundle, state.readinessCache[readinessCacheKey(bundle.project_id, ver)] || null);
    renderHeroObjectsBar(bundle, state.heroObjects);
    syncEmergentSidebar();

    // Swarm trail & lazy Virtual Cricut VM preflight fetch (async, guarded by renderNonce)
    loadSwarmTrail(bundle, state.renderNonce);
    if (stage === "built" && files.cricut_svg) {
      loadProjectReadiness(bundle, state.renderNonce);
    } else {
      renderExportVmPreflight(null, "Virtual Cricut: Pending");
    }
    renderSavedProjectsList();
    if (instruments && typeof instruments.onProjectRendered === "function") {
      instruments.onProjectRendered(bundle, { prevProjectId });
    }
  }

  function renderQaChecks(bundle) {
    if (!els.qaChecksGrid) return;
    const checks =
      bundle && bundle.qa_checks && typeof bundle.qa_checks === "object" && !Array.isArray(bundle.qa_checks)
        ? bundle.qa_checks
        : {};
    const keys = Object.keys(checks);
    els.qaChecksGrid.innerHTML = "";
    if (!keys.length) {
      const p = document.createElement("p");
      p.className = "empty-hint";
      p.textContent = "Build physical cut layers to run 10-point Cricut Joy Xtra QA certification.";
      els.qaChecksGrid.appendChild(p);
      return;
    }
    if (els.wasmStatusText) {
      els.wasmStatusText.textContent = bundle.wasm_pass
        ? `CriCanvas.wasm PASS · Compiled ${bundle.compiled_w_mm || "—"} × ${bundle.compiled_h_mm || "—"} mm`
        : "CriCanvas.wasm verification pending";
    }
    keys.forEach((k) => {
      const ok = Boolean(checks[k]);
      const item = document.createElement("div");
      item.className = `qa-check-item ${ok ? "qa-check-item--pass" : "qa-check-item--fail"}`;
      item.textContent = `${ok ? "✓" : "✕"} ${k.replace(/^\d+_/, "").replace(/_/g, " ")}`;
      els.qaChecksGrid.appendChild(item);
    });
  }

  function renderSwatchesList(bundle) {
    if (!els.swatchesList) return;
    els.swatchesList.innerHTML = "";
    const swatches =
      bundle && Array.isArray(bundle.swatches)
        ? bundle.swatches.filter((s) => s && typeof s === "object" && !Array.isArray(s))
        : [];
    const stage = inferProjectStage(bundle);
    const rawOv = bundle && bundle.spec && typeof bundle.spec === "object" ? bundle.spec.layer_color_overrides : null;
    const overrides = rawOv && typeof rawOv === "object" && !Array.isArray(rawOv) ? rawOv : {};
    const specFinishes = normalizePaletteFinishesMap(bundle && bundle.spec && bundle.spec.palette_finishes) || {};
    const showAllFinishBadges = Boolean(
      (bundle && bundle.spec && bundle.spec.palette_locked) ||
      Object.keys(specFinishes).length > 0 ||
      swatches.some((s) => s && s.finish && normalizePaperFinish(s.finish) !== "matte")
    );

    if (els.resetAllLayerColorsBtn) {
      els.resetAllLayerColorsBtn.classList.toggle("hidden", stage !== "built" || Object.keys(overrides).length === 0);
    }
    if (!swatches.length) {
      const p = document.createElement("p");
      p.className = "empty-hint";
      p.textContent = "Translate to a flat cardstock plan or build layers to inspect and swap cardstock swatches.";
      els.swatchesList.appendChild(p);
      updateLayerRecolorBar();
      return;
    }

    swatches.forEach((sw, fallbackIdx) => {
      const lidx = finiteNum(sw.layer_idx, fallbackIdx, 0, 99);
      const pending = Object.prototype.hasOwnProperty.call(state.pendingLayerSwaps, lidx)
        ? state.pendingLayerSwaps[lidx]
        : undefined;
      const displayHex = normalizeHex(pending !== undefined && pending !== null ? pending : sw.swatch_hex) || "#808080";

      const row = document.createElement("div");
      row.className = "swatch-row";

      const main = document.createElement("div");
      main.className = "swatch-row-main";

      const chipBtn = document.createElement("button");
      chipBtn.type = "button";
      chipBtn.className = "swatch-chip-btn";
      if (chipBtn.style) chipBtn.style.background = displayHex;
      const hexNorm = normalizeHex(displayHex) || displayHex;
      const rowFinish = normalizePaperFinish(sw.finish || specFinishes[hexNorm] || "matte");
      if (rowFinish !== "matte") chipBtn.classList.add(`swatch-chip-dot--${rowFinish}`);
      chipBtn.dataset.swapLayer = String(lidx);
      chipBtn.title = "Swap cardstock color";
      chipBtn.addEventListener("click", () => {
        state.activeSwapLayerIdx = state.activeSwapLayerIdx === lidx ? null : lidx;
        renderSwatchesList(bundle);
      });

      const info = document.createElement("div");
      info.className = "swatch-info";
      const nameEl = document.createElement("div");
      nameEl.className = "swatch-name";
      const roleStr = safeStr(sw.role);
      const swDisplayName = safeStr(sw.swatch_name) || swatchName(displayHex);
      nameEl.textContent = `L${String(lidx).padStart(2, "0")} · ${pending !== undefined ? swatchName(displayHex) : swDisplayName}${roleStr ? ` (${roleStr.replace(/_/g, " ")})` : ""}`;
      const subEl = document.createElement("div");
      subEl.className = "swatch-sub";
      subEl.textContent = `${displayHex}${pending !== undefined ? " · pending swap" : ""}`;
      info.appendChild(nameEl);
      info.appendChild(subEl);

      const bond = document.createElement("span");
      const bStr = safeStr(sw.bonding, "FOAM_TAPE").toUpperCase();
      bond.className = `bond-badge${bStr === "FLAT_GLUE" ? " bond-badge--flat" : bStr === "FOAM_TAPE" ? " bond-badge--foam" : ""}`;
      bond.textContent =
        bStr === "BASE_SHEET"
          ? "BASE"
          : bStr === "FLAT_GLUE"
            ? sw.piece_count > 1
              ? `FLAT GLUE · ${sw.piece_count} pcs`
              : "FLAT GLUE"
            : "FOAM";

      const swapBtn = document.createElement("button");
      swapBtn.type = "button";
      swapBtn.className = "btn btn-ghost btn-xs";
      swapBtn.textContent = state.activeSwapLayerIdx === lidx ? "Close" : "Swap";
      swapBtn.addEventListener("click", () => {
        state.activeSwapLayerIdx = state.activeSwapLayerIdx === lidx ? null : lidx;
        renderSwatchesList(bundle);
      });

      main.appendChild(chipBtn);
      main.appendChild(info);
      if (showAllFinishBadges || rowFinish !== "matte") {
        const finPill = createFinishBadge(rowFinish, {
          title: `Paper finish: ${rowFinish.replace(/_/g, " ")}`,
        });
        main.appendChild(finPill);
      }
      main.appendChild(bond);
      main.appendChild(swapBtn);
      row.appendChild(main);

      if (state.activeSwapLayerIdx === lidx) {
        const pop = document.createElement("div");
        pop.className = "layer-swap-popover";
        const controls = document.createElement("div");
        controls.className = "layer-swap-controls";
        const picker = document.createElement("input");
        picker.type = "color";
        picker.value = normalizeHex(displayHex) || "#C8232C";
        const hexIn = document.createElement("input");
        hexIn.type = "text";
        hexIn.value = normalizeHex(displayHex) || "#C8232C";
        hexIn.maxLength = 7;
        picker.addEventListener("input", () => {
          hexIn.value = picker.value.toUpperCase();
        });
        const setBtn = document.createElement("button");
        setBtn.type = "button";
        setBtn.className = "btn btn-primary btn-xs";
        setBtn.textContent = "Set";
        setBtn.addEventListener("click", () => {
          const hx = normalizeHex(hexIn.value);
          if (!hx) return showToast("Enter a valid #RRGGBB hex.", "error");
          state.pendingLayerSwaps[lidx] = hx;
          state.activeSwapLayerIdx = null;
          renderSwatchesList(bundle);
        });
        const rstBtn = document.createElement("button");
        rstBtn.type = "button";
        rstBtn.className = "btn btn-ghost btn-xs";
        rstBtn.textContent = "Reset";
        rstBtn.addEventListener("click", () => {
          state.pendingLayerSwaps[lidx] = null;
          state.activeSwapLayerIdx = null;
          renderSwatchesList(bundle);
        });
        controls.appendChild(picker);
        controls.appendChild(hexIn);
        controls.appendChild(setBtn);
        controls.appendChild(rstBtn);
        pop.appendChild(controls);

        const filterIn = document.createElement("input");
        filterIn.type = "search";
        filterIn.className = "layer-swap-filter";
        filterIn.placeholder = "Filter 72 cardstock swatches…";
        const grid = document.createElement("div");
        grid.className = "layer-swap-grid";

        const fillGrid = () => {
          const q = filterIn.value.trim().toLowerCase();
          grid.innerHTML = "";
          state.swatchCatalog
            .filter((s) => !q || s.name.toLowerCase().includes(q) || s.hex.toLowerCase().includes(q))
            .forEach((s) => {
              const dot = document.createElement("button");
              dot.type = "button";
              dot.className = "layer-swap-swatch-dot";
              if (dot.style) dot.style.background = s.hex;
              dot.title = `${s.name} (${s.hex})`;
              dot.addEventListener("click", () => {
                state.pendingLayerSwaps[lidx] = s.hex;
                state.activeSwapLayerIdx = null;
                renderSwatchesList(bundle);
              });
              grid.appendChild(dot);
            });
        };
        filterIn.addEventListener("input", fillGrid);
        fillGrid();
        pop.appendChild(filterIn);
        pop.appendChild(grid);
        row.appendChild(pop);
      }
      els.swatchesList.appendChild(row);
    });
    updateLayerRecolorBar();
  }

  function updateLayerRecolorBar() {
    if (!els.layerRecolorBar) return;
    const count = Object.keys(state.pendingLayerSwaps).length;
    els.layerRecolorBar.classList.toggle("hidden", count === 0);
    if (els.layerRecolorSummary) {
      const stage = inferProjectStage(state.currentProject);
      els.layerRecolorSummary.textContent =
        stage === "built"
          ? `${count} layer swatch change${count === 1 ? "" : "s"} ready to recolor`
          : `${count} planned swatch change${count === 1 ? "" : "s"} ready to re-adapt`;
    }
  }

  async function applyPendingLayerSwaps(clearAll = false) {
    const proj = state.currentProject;
    if (!proj || state.busy) return;
    const stage = inferProjectStage(proj);

    if (stage !== "built") {
      // Pre-cut cardstock plan swatch customization: update custom_palette and re-adapt cleanly!
      const sws = proj.swatches || [];
      const newPalette = clearAll
        ? null
        : Array.from(
            new Set(
              sws
                .map((s) => {
                  const ov = state.pendingLayerSwaps[Number(s.layer_idx)];
                  return ov ? ov : s.swatch_hex;
                })
                .filter(Boolean)
            )
          );
      state.pendingLayerSwaps = {};
      state.draftSpec.custom_palette = newPalette && newPalette.length >= 2 ? newPalette : null;
      syncControlsFromDraftSpec(state.draftSpec);
      await executeAssistantTool(
        "adapt_to_cardstock_plan",
        { stage: "adapted", iterative_notes: "Apply updated cardstock swatch palette" },
        "Updated planned cardstock swatches"
      );
      return;
    }

    const overridesPayload = {};
    if (!clearAll) {
      for (const [k, v] of Object.entries(state.pendingLayerSwaps)) {
        overridesPayload[String(k)] = v;
      }
    }
    setBusy(true, "Swapping cardstock layer colors…", "Preserving cut geometry and re-certifying SVG");
    const seq = ++state.requestSeq;
    try {
      const done = await streamSseRequest(
        `/api/projects/${encodeURIComponent(proj.project_id)}/recolor-layers/stream`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ layer_color_overrides: overridesPayload, clear_all: Boolean(clearAll) }),
        },
        { onEvent: handleStreamActivityEvent }
      );
      if (seq !== state.requestSeq) return;
      setBusy(false);
      const bundle = done.bundle || done.project || done;
      renderProject(bundle, { autoFocusStage: "preview_25d" });
      appendStageMockupCard("built", bundle, {
        summary: clearAll ? "Restored original cardstock swatches across all layers." : "Updated your cardstock layer swatches cleanly in place.",
      });
      showToast("Layer swatches updated.", "success");
      loadProjects();
    } catch (err) {
      if (seq !== state.requestSeq) return;
      setBusy(false);
      if (err && err.name === "AbortError") return;
      showToast(err.message || "Recolor failed.", "error");
    }
  }

  async function loadSwarmTrail(bundle, nonce) {
    if (!els.swarmTrailCard) return;
    const files = (bundle && bundle.files) || {};
    if (!files.orchestration_trace) {
      els.swarmTrailCard.classList.add("hidden");
      return;
    }
    els.swarmTrailCard.classList.remove("hidden");
    if (files.layer_contact_sheet && els.swarmContactSheetImg && els.swarmContactSheetWrap) {
      applyMediaUrl(els.swarmContactSheetImg, withCacheBust(files.layer_contact_sheet, bundle.version || 1, nonce));
      els.swarmContactSheetWrap.classList.remove("hidden");
    } else if (els.swarmContactSheetWrap) {
      els.swarmContactSheetWrap.classList.add("hidden");
    }
    try {
      const trace = await apiFetch(withCacheBust(files.orchestration_trace, bundle.version || 1, nonce));
      if (nonce !== state.renderNonce) return;
      if (els.swarmTrailOverview) {
        els.swarmTrailOverview.textContent = `${trace.final_status || "complete"} · ${(trace.rounds || []).length} round(s)`;
      }
      if (els.swarmTrailRounds) {
        els.swarmTrailRounds.innerHTML = "";
        (trace.rounds || []).forEach((r) => {
          const item = document.createElement("div");
          item.className = "swarm-round-item";
          item.textContent = `Round ${r.round_idx}: ${(r.personas_consulted || []).join(", ")} · score ${r.critic_score}`;
          els.swarmTrailRounds.appendChild(item);
        });
      }
    } catch (_e) {
      // Optional telemetry
    }
  }

  /* ------------------------------------------------------------------
   * Hydrate Saved Project into Chat Stream + loadProjectById (smoke_test R7#1!)
   * ------------------------------------------------------------------ */

  function hydrateChatForLoadedProject(bundle) {
    if (!els.chatMessages || !bundle) return;
    hideWelcome();
    els.chatMessages.innerHTML = "";
    state.chatHistory = [];
    state.vmChatBadgeEls = [];

    const stage = inferProjectStage(bundle);
    const files = bundle.files || {};
    const sp = bundle.spec || {};
    const titleLabel = formatProjectTitle(bundle, 48);
    const promptLine = sp.prompt ? `“${sp.prompt}”` : bundle.project_id;

    appendAssistantMessage(
      `Loaded **${titleLabel}** (\`${bundle.project_id}\`, v${bundle.version || 1}) — ${promptLine}. Pick up anywhere: ask me to refine the artwork, re-adapt the flat cardstock plan, swap layer colors, or tweak the frame.`,
      { meta: formatBriefLine({ ...sp, size_preset: sizePresetFromDims(sp.w_mm, sp.h_mm) }) }
    );

    if (files.source_img && stage === "source") {
      appendStageMockupCard("source", bundle, {
        quickReplies: [
          { label: "Translate to flat cardstock", message: "Translate this concept into flat cardstock layers", run_tool: "adapt_to_cardstock_plan" },
          { label: "Build cut-ready SVG", message: "Build the physical cut-ready shadow box", run_tool: "build_and_validate_shadowbox" },
        ],
      });
    } else if (files.adapted_img && stage === "adapted") {
      appendStageMockupCard("adapted", bundle, {
        quickReplies: [
          { label: "Build cut-ready shadow box", message: "Build the physical cut layers and verify for Joy Xtra", run_tool: "build_and_validate_shadowbox" },
          { label: "Refine flat cardstock plan", message: "Simplify background details and boost foreground contrast", run_tool: "adapt_to_cardstock_plan" },
        ],
      });
    } else if (stage === "built") {
      if (files.adapted_img) {
        appendStageMockupCard("adapted", bundle);
      }
      appendStageMockupCard("built", bundle, {
        quickReplies: [
          { label: "Check Cricut readiness", message: "Check if this is ready to cut on my Cricut Joy Xtra", run_tool: "inspect_cut_readiness" },
          { label: "Switch frame shape", message: `Switch frame to ${sp.frame_shape === "oval" ? "scalloped" : "oval"}`, run_tool: "fast_edit_layers" },
          { label: "Re-adapt cardstock plan", message: "Try again from the cardstock plan with bolder foreground depth", run_tool: "adapt_to_cardstock_plan" },
        ],
      });
    }
  }

  async function loadProjectById(projectId) {
    state.selectedSampleId = null;
    renderSamplesGrid();
    clearUploadedFile(false);
    clearOptimizedPrompt();
    if (els.editPromptInput) els.editPromptInput.value = "";
    const seq = ++state.requestSeq;
    try {
      const bundle = await apiFetch(`/api/projects/${encodeURIComponent(projectId)}`);
      if (seq !== state.requestSeq) return;
      renderProject(bundle);
      const spLoaded = bundle.spec || {};
      revealControls([
        "size",
        "frame_shape",
        "palette",
        ...(spLoaded.custom_text ? ["custom_text"] : []),
        ...(spLoaded.filigree_style && spLoaded.filigree_style !== "none" ? ["filigree_style"] : []),
        ...(inferProjectStage(bundle) === "built" ? ["layer_count"] : []),
      ]);
      hydrateChatForLoadedProject(bundle);
      if (els.savedProjectsStrip) els.savedProjectsStrip.classList.add("hidden");
      if (els.toggleProjectsBtn) els.toggleProjectsBtn.setAttribute("aria-expanded", "false");
    } catch (err) {
      if (seq !== state.requestSeq) return;
      showToast(err.message || "Failed to load project.", "error");
    }
  }

  /* ------------------------------------------------------------------
   * Samples, Uploads, Projects & Health Loaders
   * ------------------------------------------------------------------ */

  function clearUploadedFile(showNotice = false) {
    state.uploadedFile = null;
    if (state.uploadPreviewUrl && typeof URL !== "undefined" && typeof URL.revokeObjectURL === "function") {
      URL.revokeObjectURL(state.uploadPreviewUrl);
    }
    state.uploadPreviewUrl = null;
    if (els.fileInput) els.fileInput.value = "";
    if (els.uploadPreviewWrap) els.uploadPreviewWrap.classList.add("hidden");
    if (els.dropzone) els.dropzone.classList.remove("hidden");
    if (showNotice) showToast("Removed uploaded artwork.");
  }

  function handleUploadedFile(file) {
    if (!file) return;
    if (!ALLOWED_UPLOAD_MIMES.has(file.type) && !ALLOWED_UPLOAD_EXT_RE.test(file.name || "")) {
      showToast("Upload a valid PNG, JPEG, or WebP image.", "error");
      return;
    }
    state.uploadedFile = file;
    state.selectedSampleId = null;
    renderSamplesGrid();
    if (els.uploadFilename) els.uploadFilename.textContent = file.name;
    if (els.uploadPreviewImg && typeof URL !== "undefined" && typeof URL.createObjectURL === "function") {
      state.uploadPreviewUrl = URL.createObjectURL(file);
      els.uploadPreviewImg.src = state.uploadPreviewUrl;
    }
    if (els.uploadPreviewWrap) els.uploadPreviewWrap.classList.remove("hidden");
    if (els.dropzone) els.dropzone.classList.add("hidden");
  }

  function selectSample(sample) {
    if (!sample) return;
    state.selectedSampleId = sample.id;
    clearUploadedFile(false);
    clearOptimizedPrompt();
    const preset = sample.size_preset || "5x7";
    const dims = SIZE_PRESETS[preset] || { w: 127.0, h: 177.8 };
    state.draftSpec = {
      ...state.draftSpec,
      prompt: sample.prompt || "",
      mode: sample.mode || "shadowbox_framed",
      size_preset: preset,
      w_mm: dims.w,
      h_mm: dims.h,
      frame_shape: sample.frame_shape && sample.frame_shape !== "none" ? sample.frame_shape : null,
      filigree_style: sample.filigree_style || "none",
      pack_theme: sample.pack_theme || "Custom_72_Swatch",
      max_layers: Number(sample.max_layers || 10),
      custom_text: sample.custom_text || null,
      converter_id: sample.converter_id || state.draftSpec.converter_id || "semantic_adaptation",
      custom_palette: Array.isArray(sample.custom_palette) ? [...sample.custom_palette] : null,
    };
    syncControlsFromDraftSpec(state.draftSpec);
    renderSamplesGrid();
  }

  function renderSamplesGrid() {
    const validSamples = Array.isArray(state.samples)
      ? state.samples.filter((s) => s && typeof s === "object" && !Array.isArray(s))
      : [];
    if (els.samplesGrid) {
      els.samplesGrid.innerHTML = "";
      validSamples.forEach((s) => {
        const titleTxt = safeStr(s.title, safeStr(s.id, "Sample"));
        const card = document.createElement("button");
        card.type = "button";
        card.className = `sample-card${state.selectedSampleId === s.id ? " active" : ""}`;
        const img = document.createElement("img");
        applyMediaUrl(img, s.thumb_url);
        img.alt = titleTxt;
        const t = document.createElement("div");
        t.className = "sample-card-title";
        t.textContent = titleTxt;
        card.appendChild(img);
        card.appendChild(t);
        card.addEventListener("click", () => selectSample(s));
        els.samplesGrid.appendChild(card);
      });
    }

    if (els.welcomeSamplesStrip) {
      els.welcomeSamplesStrip.innerHTML = "";
      validSamples.forEach((s) => {
        const titleTxt = safeStr(s.title, safeStr(s.id, "Sample"));
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "welcome-sample-chip";
        const img = document.createElement("img");
        applyMediaUrl(img, s.thumb_url);
        img.alt = titleTxt;
        const lbl = document.createElement("span");
        lbl.textContent = titleTxt;
        chip.appendChild(img);
        chip.appendChild(lbl);
        chip.addEventListener("click", () => {
          selectSample(s);
          appendUserMessage(`Start from studio artwork: ${titleTxt}`);
          executeAssistantTool("generate_concept_mockup", { stage: "source", sample_id: s.id }, safeStr(s.prompt));
        });
        els.welcomeSamplesStrip.appendChild(chip);
      });
    }
  }

  function renderSavedProjectsList() {
    const validProjects = Array.isArray(state.projects)
      ? state.projects.filter((p) => p && typeof p === "object" && !Array.isArray(p) && typeof p.project_id === "string" && p.project_id.trim())
      : [];
    if (els.projectsCountBadge) els.projectsCountBadge.textContent = String(validProjects.length);
    if (!els.savedProjectsList) return;
    const isStripOpen = !els.savedProjectsStrip || !els.savedProjectsStrip.classList.contains("hidden");
    if (!isStripOpen) return;

    const q = ((els.savedProjectsFilter && els.savedProjectsFilter.value) || "").trim().toLowerCase();
    const filtered = validProjects.filter((p) => {
      if (!q) return true;
      const pr = safeStr(p.spec && typeof p.spec === "object" ? p.spec.prompt : "").toLowerCase();
      return safeStr(p.project_id).toLowerCase().includes(q) || pr.includes(q);
    });

    els.savedProjectsList.innerHTML = "";
    if (!filtered.length) {
      const p = document.createElement("p");
      p.className = "empty-hint";
      p.textContent = validProjects.length ? "No crafts match that filter." : "No saved crafts yet.";
      els.savedProjectsList.appendChild(p);
      return;
    }

    filtered.forEach((proj) => {
      const card = document.createElement("button");
      card.type = "button";
      const isCur = state.currentProject && state.currentProject.project_id === proj.project_id;
      const st = inferProjectStage(proj);
      const sev = getSevereDefects(proj);
      const isBlocked = sev.length > 0 || (st === "built" && proj.ready_to_cut === false);
      card.className = `project-card${isCur ? " active" : ""}${isBlocked ? " project-card--blocked" : ""}`;
      card.title = isBlocked && sev.length
        ? `${proj.project_id} (v${proj.version || 1}) — Blocked: ${sev.length} severe defect(s)`
        : `${proj.project_id} (v${proj.version || 1})`;
      const files = proj.files || {};
      const thumbUrl = files.preview_25d || files.adapted_img || files.source_img || "";
      const img = document.createElement("img");
      img.loading = "lazy";
      img.decoding = "async";
      if (thumbUrl) applyMediaUrl(img, withCacheBust(thumbUrl, proj.version || 1));
      img.alt = formatProjectTitle(proj, 32);
      const info = document.createElement("div");
      info.className = "project-card-body project-card-info";
      const title = document.createElement("div");
      title.className = "project-card-title";
      title.textContent = formatProjectTitle(proj, 28);
      const prompt = document.createElement("div");
      prompt.className = "project-card-prompt";
      prompt.textContent = (proj.spec && proj.spec.prompt) || proj.project_id;
      const meta = document.createElement("div");
      meta.className = "project-card-meta";
      if (isBlocked) {
        const blkTag = document.createElement("span");
        blkTag.className = "project-blocked-tag";
        blkTag.textContent = "Blocked";
        meta.appendChild(blkTag);
        const tail = document.createElement("span");
        tail.textContent = sev.length
          ? `${sev.length} severe · ${proj.layers || 0}L · v${proj.version || 1}`
          : `${proj.layers || 0}L · v${proj.version || 1}`;
        meta.appendChild(tail);
      } else {
        meta.textContent =
          st === "built"
            ? `QA ${proj.qa_score} · ${proj.layers}L · v${proj.version || 1}`
            : st === "adapted"
              ? `Cardstock Plan · v${proj.version || 1}`
              : `Concept Draft · v${proj.version || 1}`;
      }
      info.appendChild(title);
      info.appendChild(prompt);
      info.appendChild(meta);
      card.appendChild(img);
      card.appendChild(info);
      card.addEventListener("click", () => loadProjectById(proj.project_id));
      els.savedProjectsList.appendChild(card);
    });
  }

  async function loadHealth() {
    try {
      const data = await apiFetch("/api/health");
      state.hasGeminiKey = Boolean(data.has_gemini_key);
      state.converters = Array.isArray(data.converters) ? data.converters : [];

      if (els.serverStatusPill) {
        els.serverStatusPill.classList.remove("status-pill--muted", "status-pill--err");
        els.serverStatusPill.classList.add("status-pill--ok");
      }
      if (els.serverStatusText) {
        els.serverStatusText.textContent = state.hasGeminiKey ? "Studio Ready · Gemini" : "Studio Ready · Local";
      }
      if (els.geminiKeyHint) {
        els.geminiKeyHint.textContent = state.hasGeminiKey
          ? "Server Gemini API key detected — live Gemini 4 reasoning & concept rendering active."
          : "No server Gemini key detected. Add one here or use uploads / starter art / offline sketches.";
      }

      if (els.converterSelect && state.converters.length) {
        const preserved =
          state.preferredConverterId ||
          (state.currentProject && state.currentProject.spec && state.currentProject.spec.converter_id) ||
          els.converterSelect.value;
        els.converterSelect.innerHTML = "";
        state.converters.forEach((c) => {
          const opt = document.createElement("option");
          opt.value = c.id;
          opt.textContent = c.description ? `${c.id} — ${c.description}` : c.id;
          els.converterSelect.appendChild(opt);
        });
        if (preserved) {
          const exists = state.converters.some((c) => c.id === preserved);
          if (!exists) {
            const opt = document.createElement("option");
            opt.value = preserved;
            opt.textContent = preserved;
            els.converterSelect.appendChild(opt);
          }
          els.converterSelect.value = preserved;
        }
      }
    } catch (_err) {
      if (els.serverStatusPill) {
        els.serverStatusPill.classList.remove("status-pill--muted", "status-pill--ok");
        els.serverStatusPill.classList.add("status-pill--err");
      }
      if (els.serverStatusText) els.serverStatusText.textContent = "Server Offline";
    }
  }

  async function loadSamples() {
    try {
      const data = await apiFetch("/api/samples");
      state.samples = Array.isArray(data.samples) ? data.samples : [];
      renderSamplesGrid();
    } catch (_e) {
      state.samples = [];
    }
  }

  async function loadProjects() {
    try {
      const data = await apiFetch("/api/projects");
      state.projects = Array.isArray(data.projects) ? data.projects : [];
      renderSavedProjectsList();
    } catch (_e) {
      // Ignore transient errors
    }
  }

  async function loadSwatches() {
    try {
      const data = await apiFetch("/api/swatches");
      state.swatchCatalog = Array.isArray(data.swatches) ? data.swatches : [];
      state.swatchHexToName = {};
      state.swatchCatalog.forEach((s) => {
        const hx = normalizeHex(s.hex);
        if (hx) state.swatchHexToName[hx] = s.name;
      });
      renderSwatchCatalogGrid();
      updateBriefSummaryAndLightTable();
    } catch (_e) {
      // Optional
    }
  }

  /* ------------------------------------------------------------------
   * Legacy / Power-User Drawer Handlers (Optimize, One-Shot Generate, Reconvert, Edit, Resume)
   * ------------------------------------------------------------------ */

  async function handleOptimizePrompt() {
    const promptVal = (els.promptInput && els.promptInput.value.trim()) || state.draftSpec.prompt || "";
    const modeVal = (els.modeSelect && els.modeSelect.value) || state.draftSpec.mode || "shadowbox_framed";
    const textVal = (els.bannerTextInput && els.bannerTextInput.value.trim()) || null;
    const mySeq = ++state.optimizeSeq;
    try {
      const res = await apiFetch("/api/optimize-prompt", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: promptVal,
          mode: modeVal,
          custom_text: textVal,
          custom_palette: state.customPalette.length >= 2 ? state.customPalette : null,
        }),
      });
      if (mySeq !== state.optimizeSeq) return;
      if (els.optimizedPromptText) els.optimizedPromptText.value = res.optimized_prompt || "";
      if (els.optimizedPromptBox) els.optimizedPromptBox.classList.remove("hidden");
      const copied = await copyToClipboard(res.optimized_prompt || "");
      showToast(copied ? "Optimized cardstock prompt copied!" : "Optimized prompt ready below.", "success");
    } catch (err) {
      if (mySeq !== state.optimizeSeq) return;
      showToast(err.message || "Could not optimize prompt.", "error");
    }
  }

  async function handleOneShotGenerateSubmit(ev) {
    if (ev && typeof ev.preventDefault === "function") ev.preventDefault();
    if (state.busy) return;
    const sp = readDraftSpecFromControls();
    if (!sp.prompt.trim()) {
      showToast("Describe your craft prompt first.", "error");
      return;
    }
    if (state.customPalette.length === 1) {
      showToast("Custom palette needs at least 2 colors (or clear it).", "error");
      return;
    }
    openControlsDrawer(false);
    appendUserMessage(`One-shot build: ${sp.prompt.trim()}`);
    if (state.uploadedFile) {
      setBusy(true, "Building full cut-ready shadow box from uploaded art…", formatBriefLine(sp));
      const fd = new FormData();
      fd.append("prompt", sp.prompt.trim());
      fd.append("mode", sp.mode);
      fd.append("size_preset", sp.size_preset === "custom" ? "5x7" : sp.size_preset);
      fd.append("frame_shape", sp.frame_shape || "none");
      fd.append("filigree_style", sp.filigree_style || "none");
      fd.append("pack_theme", sp.pack_theme || "Custom_72_Swatch");
      fd.append("max_layers", String(sp.max_layers || 10));
      fd.append("converter_id", sp.converter_id || "semantic_adaptation");
      fd.append("adaptation_latitude", sp.adaptation_latitude || "balanced");
      fd.append("allow_multipiece_applique", sp.allow_multipiece_applique ? "true" : "false");
      fd.append("use_semantic_adaptation", sp.use_semantic_adaptation ? "true" : "false");
      fd.append("swarm_personas", String(sp.swarm_personas || 3));
      fd.append("medium_autonomy", sp.medium_autonomy ? "true" : "false");
      fd.append("enable_pen_accents", sp.enable_pen_accents ? "true" : "false");
      fd.append("max_orchestration_rounds", String(sp.max_orchestration_rounds || 3));
      if (sp.custom_text) fd.append("custom_text", sp.custom_text);
      if (sp.custom_palette && sp.custom_palette.length >= 2) fd.append("custom_palette", JSON.stringify(sp.custom_palette));
      if (sp.palette_locked) fd.append("palette_locked", "true");
      if (sp.palette_finishes) fd.append("palette_finishes", JSON.stringify(normalizePaletteFinishesMap(sp.palette_finishes)));
      if (sp.style_profile) fd.append("style_profile", sp.style_profile);
      if (sp.zone_foam_mm != null) fd.append("zone_foam_mm", String(sp.zone_foam_mm));
      if (sp.font_style) fd.append("font_style", sp.font_style);
      if (sp.lettering_mode) fd.append("lettering_mode", sp.lettering_mode);
      const apiKey = (els.geminiKeyInput && els.geminiKeyInput.value.trim()) || "";
      if (apiKey) fd.append("api_key", apiKey);
      fd.append("file", state.uploadedFile);
      const seq = ++state.requestSeq;
      try {
        const done = await streamSseRequest("/api/generate/stream", { method: "POST", body: fd }, { onEvent: handleStreamActivityEvent });
        if (seq !== state.requestSeq) return;
        setBusy(false);
        const bundle = done.bundle || done.project || done;
        renderProject(bundle, { autoFocusStage: "preview_25d" });
        appendStageMockupCard("built", bundle, { summary: `Certified **${bundle.qa_score}** (${bundle.layers} layers, ~${bundle.est_cut_min} min).` });
        loadProjects();
      } catch (err) {
        if (seq !== state.requestSeq) return;
        setBusy(false);
        if (err && err.name === "AbortError") return;
        showToast(err.message || "Generation failed.", "error");
      }
      return;
    }
    await executeAssistantTool("build_and_validate_shadowbox", { stage: "build" }, sp.prompt.trim());
  }

  async function handleReconvert() {
    if (!state.currentProject || state.busy) return;
    const sp = readDraftSpecFromControls();
    openControlsDrawer(false);
    setBusy(true, "Re-converting locked source artwork…", formatBriefLine(sp));
    const seq = ++state.requestSeq;
    const apiKey = (els.geminiKeyInput && els.geminiKeyInput.value.trim()) || undefined;
    try {
      const body = {
        prompt: sp.prompt,
        mode: sp.mode,
        size_preset: sp.size_preset,
        frame_shape: sp.frame_shape || "none",
        filigree_style: sp.filigree_style || "none",
        pack_theme: sp.pack_theme,
        max_layers: sp.max_layers,
        custom_text: sp.custom_text,
        converter_id: sp.converter_id,
        adaptation_latitude: sp.adaptation_latitude,
        allow_multipiece_applique: sp.allow_multipiece_applique,
        use_semantic_adaptation: sp.use_semantic_adaptation,
        custom_palette: sp.custom_palette,
        palette_locked: Boolean(sp.palette_locked),
        palette_finishes: normalizePaletteFinishesMap(sp.palette_finishes),
        style_profile: sp.style_profile || "classic",
        zone_foam_mm: Number(sp.zone_foam_mm || 0.8),
        font_style: sp.font_style || "auto",
        lettering_mode: sp.allow_multipiece_applique ? (sp.lettering_mode || "stencil_cutout") : "stencil_cutout",
        swarm_personas: sp.swarm_personas,
        medium_autonomy: sp.medium_autonomy,
        enable_pen_accents: sp.enable_pen_accents,
        max_orchestration_rounds: sp.max_orchestration_rounds,
      };
      if (sp.size_preset === "custom") {
        body.w_mm = sp.w_mm;
        body.h_mm = sp.h_mm;
      }
      if (apiKey) body.api_key = apiKey;
      const done = await streamSseRequest(
        `/api/projects/${encodeURIComponent(state.currentProject.project_id)}/reconvert/stream`,
        { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) },
        { onEvent: handleStreamActivityEvent }
      );
      if (seq !== state.requestSeq) return;
      setBusy(false);
      const bundle = done.bundle || done.project || done;
      renderProject(bundle, { autoFocusStage: "preview_25d" });
      appendStageMockupCard("built", bundle, { summary: `Re-converted on locked source — certified **${bundle.qa_score}**.` });
      loadProjects();
    } catch (err) {
      if (seq !== state.requestSeq) return;
      setBusy(false);
      if (err && err.name === "AbortError") return;
      showToast(err.message || "Re-convert failed.", "error");
    }
  }

  async function handleDirectEditSubmit(ev, presetPrompt = null) {
    if (ev && typeof ev.preventDefault === "function") ev.preventDefault();
    const editTxt = String(presetPrompt != null ? presetPrompt : (els.editPromptInput && els.editPromptInput.value) || "").trim();
    if (!editTxt || !state.currentProject || state.busy) return;
    if (els.editPromptInput) els.editPromptInput.value = "";
    openControlsDrawer(false);
    appendUserMessage(editTxt);
    await executeAssistantTool("fast_edit_layers", { stage: "build", edit_prompt: editTxt }, editTxt);
  }

  async function handleRunResume() {
    const ckpt = state.activeResumeCheckpoint;
    if (!ckpt || !state.currentProject || state.busy) return;
    const sp = readDraftSpecFromControls();
    const notes = (els.resumeIterativeNotes && els.resumeIterativeNotes.value.trim()) || "";
    if (els.resumeDrawer) els.resumeDrawer.classList.add("hidden");
    openControlsDrawer(false);

    if (inferProjectStage(state.currentProject) !== "built") {
      await executeAssistantTool(
        ckpt === "source" ? "adapt_to_cardstock_plan" : "build_and_validate_shadowbox",
        { stage: ckpt === "source" ? "adapted" : "build", iterative_notes: notes },
        notes
      );
      return;
    }

    setBusy(true, `Resuming from ${ckpt} checkpoint…`, notes || formatBriefLine(sp));
    const seq = ++state.requestSeq;
    const apiKey = (els.geminiKeyInput && els.geminiKeyInput.value.trim()) || undefined;
    const payload = {
      resume_from: ckpt,
      iterative_notes: ckpt === "source" ? notes : "",
      spec_updates: {
        frame_shape: sp.frame_shape || "none",
        filigree_style: sp.filigree_style,
        pack_theme: sp.pack_theme,
        max_layers: sp.max_layers,
        custom_text: sp.custom_text,
        custom_palette: sp.custom_palette,
        palette_locked: Boolean(sp.palette_locked),
        palette_finishes: normalizePaletteFinishesMap(sp.palette_finishes),
        style_profile: sp.style_profile || "classic",
        zone_foam_mm: Number(sp.zone_foam_mm || 0.8),
        font_style: sp.font_style || "auto",
        lettering_mode: sp.allow_multipiece_applique ? (sp.lettering_mode || "stencil_cutout") : "stencil_cutout",
        ergonomic_preset: sp.ergonomic_preset || "standard",
        time_budget_min: sp.time_budget_min != null ? Number(sp.time_budget_min) : null,
        heirloom_dedication: sp.heirloom_dedication || null,
        heirloom_keepsake_pocket: Boolean(sp.heirloom_keepsake_pocket),
        personal_inlay_motif: sp.personal_inlay_motif || "none",
        converter_id: sp.converter_id,
        mode: sp.mode,
        adaptation_latitude: sp.adaptation_latitude,
        allow_multipiece_applique: sp.allow_multipiece_applique,
        enable_pen_accents: sp.enable_pen_accents,
        use_semantic_adaptation: sp.use_semantic_adaptation,
        w_mm: sp.w_mm,
        h_mm: sp.h_mm,
      },
      swarm_personas: sp.swarm_personas,
      medium_autonomy: sp.medium_autonomy,
      enable_pen_accents: sp.enable_pen_accents,
      max_orchestration_rounds: sp.max_orchestration_rounds,
    };
    if (apiKey) payload.api_key = apiKey;

    try {
      const done = await streamSseRequest(
        `/api/projects/${encodeURIComponent(state.currentProject.project_id)}/resume/stream`,
        { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) },
        { onEvent: handleStreamActivityEvent }
      );
      if (seq !== state.requestSeq) return;
      setBusy(false);
      const bundle = done.bundle || done.project || done;
      renderProject(bundle, { autoFocusStage: "preview_25d" });
      const sevCnt = getSevereDefects(bundle).length;
      appendStageMockupCard("built", bundle, {
        summary: sevCnt
          ? `Resumed from **${ckpt}**, but **${sevCnt} severe defect(s)** still block cutting.`
          : `Resumed from **${ckpt}** — certified **${bundle.qa_score}**.`,
      });
      loadProjects();
    } catch (err) {
      if (seq !== state.requestSeq) return;
      setBusy(false);
      if (err && err.name === "AbortError") return;
      if (err && err.payload && Array.isArray(err.payload.severe_defects) && err.payload.severe_defects.length) {
        const failedBundle = err.payload.bundle || err.payload.project;
        if (failedBundle) {
          failedBundle.severe_defects = err.payload.severe_defects;
          failedBundle.ready_to_cut = false;
          renderProject(failedBundle, { autoFocusStage: "preview_25d" });
          appendStageMockupCard("built", failedBundle, {
            summary: `Resume blocked: ${err.payload.severe_defects.length} severe defect(s) detected.`,
          });
          loadProjects();
        } else {
          renderSevereBlockerBanner(err.payload.severe_defects);
        }
      }
      showToast(err.message || "Resume failed.", "error");
    }
  }

  async function handleAutoFixSevere() {
    const proj = state.currentProject;
    if (!proj || !proj.project_id || state.busy) return;
    const defects = getActiveSevereDefects(proj);
    const defectLines = defects
      .slice(0, 6)
      .map((d) => `[${d.code}] ${d.target}: ${d.message}`)
      .join("; ");
    const instruction = defectLines
      ? `Auto-fix severe craft defects and re-stage cleanly: ${defectLines}`
      : "Auto-fix severe hero geometry, typography, and visual recognition defects and re-stage cleanly.";

    appendUserMessage(
      `Auto-Fix & Re-stage (${defects.length || "detected"} severe defect${defects.length === 1 ? "" : "s"})`
    );
    setBusy(
      true,
      "Auto-fixing severe craft defects & re-staging…",
      "Resuming from adapted cardstock plan to repair blocked hero & typography defects"
    );
    const seq = ++state.requestSeq;
    const apiKey = (els.geminiKeyInput && els.geminiKeyInput.value.trim()) || undefined;
    const payload = {
      resume_from: "adapted",
      instruction,
      iterative_notes: instruction,
    };
    if (apiKey) payload.api_key = apiKey;

    try {
      const res = await apiFetch(`/api/projects/${encodeURIComponent(proj.project_id)}/resume`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (seq !== state.requestSeq) return;
      setBusy(false);
      const bundle = res && (res.bundle || res.project || res);
      if (bundle && bundle.project_id) {
        delete state.readinessCache[readinessCacheKey(bundle.project_id, bundle.version || 1)];
        renderProject(bundle, { autoFocusStage: "preview_25d" });
        const remaining = getSevereDefects(bundle);
        appendStageMockupCard("built", bundle, {
          summary: remaining.length
            ? `Re-staged from adapted plan, but **${remaining.length} severe defect${remaining.length === 1 ? "" : "s"}** still require attention before cutting.`
            : `Auto-fix complete — certified **${bundle.qa_score} (${bundle.qa_overall})** and cleared for Cricut Joy Xtra!`,
        });
        showToast(
          remaining.length ? `${remaining.length} severe defect(s) still present.` : "Severe defects cleared — craft is cut-ready!",
          remaining.length ? "error" : "success"
        );
        loadProjects();
      }
    } catch (err) {
      if (seq !== state.requestSeq) return;
      setBusy(false);
      if (err && err.payload && Array.isArray(err.payload.severe_defects) && err.payload.severe_defects.length) {
        const failedBundle = err.payload.bundle || err.payload.project;
        if (failedBundle && failedBundle.project_id) {
          failedBundle.severe_defects = err.payload.severe_defects;
          failedBundle.ready_to_cut = false;
          renderProject(failedBundle, { autoFocusStage: "preview_25d" });
          appendStageMockupCard("built", failedBundle, {
            summary: `Auto-fix re-stage still blocked by **${err.payload.severe_defects.length} severe defect(s)**.`,
          });
          loadProjects();
        } else {
          renderSevereBlockerBanner(err.payload.severe_defects);
          appendAssistantMessage(`Auto-fix still blocked by severe defects: ${err.message || "manual refinement needed."}`);
        }
      } else {
        appendAssistantMessage(`Auto-fix could not finish: ${err.message || "unexpected error."}`);
      }
      showToast(err.message || "Auto-fix & re-stage failed.", "error");
    }
  }

  /* ------------------------------------------------------------------
   * Cricut Design Space Bridge (Dry-Run Safe — NEVER Auto-Go!)
   * ------------------------------------------------------------------ */

  function renderCricutStatus(st) {
    state.cricutStatus = st;
    if (!els.cricutStatusPill || !els.cricutStatusText) return;
    els.cricutStatusPill.classList.remove("status-pill--muted", "status-pill--ok", "status-pill--warn", "status-pill--err");
    if (st && st.bridge_ready) {
      els.cricutStatusPill.classList.add("status-pill--ok");
      els.cricutStatusText.textContent = st.active_machine ? `Bridge Ready · ${st.active_machine}` : "Bridge Ready";
    } else if (st && st.design_space_running) {
      els.cricutStatusPill.classList.add("status-pill--warn");
      els.cricutStatusText.textContent = "Design Space Running (No Bridge)";
    } else {
      els.cricutStatusPill.classList.add("status-pill--muted");
      els.cricutStatusText.textContent = "Bridge Not Connected";
    }
    if (els.cricutLaunchBridgeBtn) {
      els.cricutLaunchBridgeBtn.textContent =
        st && st.design_space_running && !st.bridge_ready ? "Relaunch in Bridge Mode" : "Launch Bridge Mode";
    }
  }

  async function refreshCricutStatus() {
    try {
      const st = await apiFetch("/api/cricut/status");
      renderCricutStatus(st);
    } catch (_e) {
      renderCricutStatus(null);
    }
  }

  function getCricutReadinessChecklist() {
    return {
      mat_loaded: Boolean(els.cricutCheckMatLoaded && els.cricutCheckMatLoaded.checked),
      tool_clamped: Boolean(els.cricutCheckToolClamped && els.cricutCheckToolClamped.checked),
      area_clear: Boolean(els.cricutCheckAreaClear && els.cricutCheckAreaClear.checked),
    };
  }

  function isCricutReadinessConfirmed() {
    const c = getCricutReadinessChecklist();
    return Boolean(c.mat_loaded && c.tool_clamped && c.area_clear);
  }

  function syncCricutGoButtonState() {
    if (!els.cricutActionGoBtn) return;
    els.cricutActionGoBtn.disabled = !(state.cricutGoControlEnabled && isCricutReadinessConfirmed());
  }

  function resetCricutReadinessChecklist() {
    if (els.cricutCheckMatLoaded) els.cricutCheckMatLoaded.checked = false;
    if (els.cricutCheckToolClamped) els.cricutCheckToolClamped.checked = false;
    if (els.cricutCheckAreaClear) els.cricutCheckAreaClear.checked = false;
    syncCricutGoButtonState();
  }

  function renderCricutLayerVerification(lv) {
    if (!els.cricutLayerVerifyBadge) return;
    els.cricutLayerVerifyBadge.classList.remove("meta-pill--ok", "meta-pill--err");
    if (!lv || typeof lv !== "object") {
      els.cricutLayerVerifyBadge.textContent = "Layers: Unchecked";
      if (els.cricutLayerVerifyDetail) {
        els.cricutLayerVerifyDetail.textContent = "";
        els.cricutLayerVerifyDetail.classList.add("hidden");
      }
      return;
    }
    const ok = Boolean(lv.ok && lv.verified !== false);
    els.cricutLayerVerifyBadge.classList.add(ok ? "meta-pill--ok" : "meta-pill--err");
    const expLayers = lv.expected && lv.expected.layers != null ? `${lv.expected.layers}L` : "";
    const phase = lv.phase || lv.verification_scope || "";
    els.cricutLayerVerifyBadge.textContent = ok
      ? `Layers: Verified${expLayers ? ` (${expLayers})` : ""}`
      : `Layers: Mismatch${phase ? ` (${phase})` : ""}`;
    if (els.cricutLayerVerifyDetail) {
      const mismatches = Array.isArray(lv.mismatches) ? lv.mismatches.filter(Boolean) : [];
      if (mismatches.length) {
        els.cricutLayerVerifyDetail.textContent = mismatches.join(" · ");
        els.cricutLayerVerifyDetail.classList.remove("hidden");
      } else {
        const matsTxt =
          lv.observed && lv.observed.visible_mat_count ? `${lv.observed.visible_mat_count} mat(s) verified` : "";
        els.cricutLayerVerifyDetail.textContent = matsTxt;
        els.cricutLayerVerifyDetail.classList.toggle("hidden", !matsTxt);
      }
    }
  }

  function renderCricutRecommendedMaterial(recMat, perMat) {
    if (!els.cricutRecommendedMaterial) return;
    const mat = safeStr(recMat).trim();
    if (!mat) {
      els.cricutRecommendedMaterial.textContent = "";
      els.cricutRecommendedMaterial.classList.add("hidden");
      return;
    }
    const uniqueMats = Array.isArray(perMat)
      ? Array.from(new Set(perMat.map((m) => safeStr(m && m.material).trim()).filter(Boolean)))
      : [];
    const extra = uniqueMats.length > 1 ? ` · Per-mat finishes: ${uniqueMats.join(", ")}` : "";
    els.cricutRecommendedMaterial.textContent = `Recommended material: ${mat}${extra}`;
    els.cricutRecommendedMaterial.classList.remove("hidden");
    if (els.cricutCustomMaterialInput && !els.cricutCustomMaterialInput.value.trim()) {
      els.cricutCustomMaterialInput.value = mat;
    }
  }

  function renderCricutCutState(cs) {
    if (!cs) return;
    if (els.cricutPhaseBadge) els.cricutPhaseBadge.textContent = cs.phase || "Idle";
    if (els.cricutMatReadout && cs.mat_info) {
      const idx = cs.mat_info.active_mat_index != null ? cs.mat_info.active_mat_index : 1;
      const tot = cs.mat_info.visible_mat_count || 0;
      els.cricutMatReadout.textContent = tot ? `Mat ${idx} of ${tot}${cs.selected_material ? ` · ${cs.selected_material}` : ""}` : "";
    }
    if (els.cricutToolPrompt) els.cricutToolPrompt.textContent = cs.tool_prompt_text || "";
    const ctrls = cs.controls || {};
    state.cricutGoControlEnabled = Boolean(ctrls.go && ctrls.go.enabled);
    syncCricutGoButtonState();
    if (els.cricutActionUnloadBtn) els.cricutActionUnloadBtn.disabled = !(ctrls.unload && ctrls.unload.enabled);
    if (els.cricutActionNextBtn) els.cricutActionNextBtn.disabled = !(ctrls.next_mat && ctrls.next_mat.enabled);
    if (els.cricutActionFinishBtn) els.cricutActionFinishBtn.disabled = !(ctrls.finish && ctrls.finish.enabled);
  }

  async function pollCricutCutStateOnce() {
    try {
      const cs = await apiFetch("/api/cricut/cut-state");
      renderCricutCutState(cs);
    } catch (_e) {
      // Ignore while bridge disconnected
    }
  }

  function setCricutCutPanelOpen(open) {
    if (els.cricutCutPanel) els.cricutCutPanel.classList.toggle("hidden", !open);
    if (state.cricutPollTimer) {
      clearInterval(state.cricutPollTimer);
      state.cricutPollTimer = null;
    }
    if (open) {
      pollCricutCutStateOnce();
      state.cricutPollTimer = setInterval(pollCricutCutStateOnce, 2500);
    }
  }

  async function handleCricutLaunch() {
    const relaunch = Boolean(state.cricutStatus && state.cricutStatus.design_space_running && !state.cricutStatus.bridge_ready);
    if (els.cricutFeedback) els.cricutFeedback.textContent = "Launching Design Space bridge…";
    try {
      const res = await apiFetch("/api/cricut/launch-bridge", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ relaunch_if_running: relaunch }),
      });
      if (res.status) renderCricutStatus(res.status);
      if (els.cricutFeedback) els.cricutFeedback.textContent = res.message || "Bridge ready.";
      showToast(res.message || "Design Space bridge active.", "success");
    } catch (err) {
      if (els.cricutFeedback) els.cricutFeedback.textContent = err.message;
      showToast(err.message || "Could not launch Design Space bridge.", "error");
    }
  }

  async function handleCricutExportLocal() {
    if (!state.currentProject) return;
    try {
      const res = await apiFetch(`/api/projects/${encodeURIComponent(state.currentProject.project_id)}/export-local`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ reveal: true }),
      });
      const msg = res.dest_dir ? `Exported to ${res.dest_dir}` : "Exported local folder.";
      if (els.cricutFeedback) els.cricutFeedback.textContent = msg;
      showToast(msg, "success");
    } catch (err) {
      showToast(err.message || "Local export failed.", "error");
    }
  }

  async function handleCricutSend() {
    if (!state.currentProject) return;
    const sevDefects = getActiveSevereDefects(state.currentProject);
    if (sevDefects.length > 0) {
      syncSevereBlockerUi(state.currentProject);
      if (els.cricutFeedback) els.cricutFeedback.textContent = CRICUT_SEND_BLOCKED_TOOLTIP;
      showToast(CRICUT_SEND_BLOCKED_TOOLTIP, "error");
      return;
    }
    resetCricutReadinessChecklist();
    if (els.cricutFeedback) els.cricutFeedback.textContent = "Sending SVG to Design Space (stops safely before Go)…";
    try {
      const res = await apiFetch(`/api/projects/${encodeURIComponent(state.currentProject.project_id)}/cricut/send`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ auto_make: true }),
      });
      setCricutCutPanelOpen(true);
      if (res.cut_state) renderCricutCutState(res.cut_state);
      renderCricutLayerVerification(res.layer_verification);
      renderCricutRecommendedMaterial(res.recommended_material || res.material_query, res.per_mat_materials);
      const msg = res.message || (res.ok ? "SVG loaded in Design Space (ready for your confirmation)." : res.error || "Send paused.");
      if (els.cricutFeedback) els.cricutFeedback.textContent = msg;
      showToast(msg, res.ok ? "success" : "info");
    } catch (err) {
      if (els.cricutFeedback) els.cricutFeedback.textContent = err.message;
      showToast(err.message || "Could not send to Design Space.", "error");
    }
  }

  async function handleCricutVerifyLayers() {
    try {
      const body =
        state.currentProject && state.currentProject.project_id ? { project_id: state.currentProject.project_id } : {};
      const res = await apiFetch("/api/cricut/verify-layers", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      renderCricutLayerVerification(res);
      if (res && res.cut_state) renderCricutCutState(res.cut_state);
      showToast(
        res && res.ok
          ? "Design Space layers verified."
          : (res && res.mismatches && res.mismatches[0]) || "Layer verification found mismatches.",
        res && res.ok ? "success" : "error"
      );
    } catch (err) {
      showToast(err.message || "Layer verification failed.", "error");
    }
  }

  async function handleCricutSelectMaterial(matName) {
    const clean = String(matName || "").trim();
    if (!clean) return;
    try {
      const res = await apiFetch("/api/cricut/select-material", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ material: clean }),
      });
      if (res.cut_state) renderCricutCutState(res.cut_state);
      showToast(res.message || `Selected ${clean}`, res.ok ? "success" : "info");
    } catch (err) {
      showToast(err.message || "Material selection failed.", "error");
    }
  }

  async function handleCricutMatAction(action) {
    const act = String(action || "").trim().toLowerCase();
    let payload = { action: act };
    if (act === "go") {
      if (!isCricutReadinessConfirmed()) {
        showToast("Confirm all 3 mat-readiness checks before triggering physical Go.", "error");
        syncCricutGoButtonState();
        return;
      }
      payload = {
        action: "go",
        confirmed_by_user: true,
        mat_readiness_confirmed: true,
        readiness_checklist: getCricutReadinessChecklist(),
        ...(state.currentProject && state.currentProject.project_id
          ? { project_id: state.currentProject.project_id }
          : {}),
      };
    }
    try {
      const res = await apiFetch("/api/cricut/mat-action", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (act === "go" || act === "next_mat") {
        resetCricutReadinessChecklist();
      }
      if (res.cut_state) renderCricutCutState(res.cut_state);
      showToast(res.message || `Mat action '${act}' triggered.`, res.ok ? "success" : "info");
    } catch (err) {
      showToast(err.message || "Mat action failed.", "error");
    }
  }

  /* ------------------------------------------------------------------
   * Session Reset ("+ New Craft") & Composer Auto-Resize
   * ------------------------------------------------------------------ */

  function startNewCraftSession() {
    if (state.busy) return;
    if (state.queueDrainTimer) {
      clearTimeout(state.queueDrainTimer);
      state.queueDrainTimer = null;
    }
    setCricutCutPanelOpen(false);
    state.cricutGoControlEnabled = false;
    resetCricutReadinessChecklist();
    renderCricutLayerVerification(null);
    renderCricutRecommendedMaterial(null, null);
    clearMessageQueue();
    state.immediateSteerMessage = null;
    state.immediateSteerRegions = null;
    state.activeTrace = null;
    state.currentProject = null;
    state.selectedSampleId = null;
    state.chatHistory = [];
    state.vmChatBadgeEls = [];
    state.pendingLayerSwaps = {};
    state.activeSwapLayerIdx = null;
    state.draftSpec = defaultDraftSpec();
    state.committedSpec = null;
    state.revealedControls.clear();
    state.justAddedControls.clear();
    state.dirtyControls.clear();
    state.heroObjects = [];
    state.showAllControls = false;
    state.sidebarOpen = false;
    state.lightTablePeekOpen = false;
    clearUploadedFile(false);
    clearOptimizedPrompt();
    syncControlsFromDraftSpec(state.draftSpec);
    renderExportVmPreflight(null, "Virtual Cricut: Pending");
    renderSamplesGrid();
    renderSavedProjectsList();

    if (els.chatMessages) els.chatMessages.innerHTML = "";
    if (els.chatWelcome) els.chatWelcome.classList.remove("hidden");
    setSessionPill("JOB // VC-001 · SPECIMEN DESK", "VIBECUT // NEW SPECIMEN");
    state.compareSplitMode = false;
    syncLightTableHeader(null);
    if (els.projectVersionBadge) els.projectVersionBadge.classList.add("hidden");
    if (els.qaCertifiedPill) els.qaCertifiedPill.classList.add("hidden");
    renderSevereBlockerBanner([]);
    renderHeroObjectsBar(null, []);
    if (els.exportSevereWarning) {
      els.exportSevereWarning.textContent = "";
      els.exportSevereWarning.classList.add("hidden");
    }
    if (els.cricutSendBtn) {
      els.cricutSendBtn.disabled = true;
      els.cricutSendBtn.title = CRICUT_SEND_DEFAULT_TOOLTIP;
    }
    if (els.downloadZipBtn) els.downloadZipBtn.textContent = "Download Bundle (ZIP)";
    if (els.lightTableDraft) els.lightTableDraft.classList.remove("hidden");
    if (els.visualArtifactStage) els.visualArtifactStage.classList.add("hidden");
    if (els.empty3dHint) els.empty3dHint.classList.remove("hidden");
    if (els.iframe3dWrap) els.iframe3dWrap.classList.add("hidden");
    if (els.emptyBlueprintHint) els.emptyBlueprintHint.classList.remove("hidden");
    if (els.blueprintStageWrap) els.blueprintStageWrap.classList.add("hidden");
    if (els.blueprintMediaWrap) els.blueprintMediaWrap.classList.add("hidden");
    if (els.openBlueprintFullLink) els.openBlueprintFullLink.classList.add("hidden");
    switchPreviewTab("25d");
    renderLivePaperSpecPreview(state.draftSpec);
    if (instruments && typeof instruments.onProjectRendered === "function") {
      instruments.onProjectRendered(null);
    }
    syncEmergentSidebar();
    safeFocus(els.chatInput);
  }

  function autoResizeChatInput() {
    if (!els.chatInput || !els.chatInput.style) return;
    if (!els.chatInput.value) {
      els.chatInput.style.height = "";
      return;
    }
    els.chatInput.style.height = "auto";
    els.chatInput.style.height = `${Math.min(130, Math.max(44, els.chatInput.scrollHeight || 44))}px`;
  }

  /* ------------------------------------------------------------------
   * Event Wiring
   * ------------------------------------------------------------------ */

  function bindEvents() {
    // Topbar
    if (els.newCraftBtn) els.newCraftBtn.addEventListener("click", startNewCraftSession);
    if (els.themeToggleBtn) {
      els.themeToggleBtn.addEventListener("click", () => {
        const nextIdx = (THEME_CYCLE.indexOf(state.themePref) + 1) % THEME_CYCLE.length;
        applyThemePref(THEME_CYCLE[nextIdx], true);
      });
    }
    if (els.toggleProjectsBtn) {
      els.toggleProjectsBtn.addEventListener("click", () => {
        if (!els.savedProjectsStrip) return;
        const willOpen = els.savedProjectsStrip.classList.contains("hidden");
        els.savedProjectsStrip.classList.toggle("hidden", !willOpen);
        els.toggleProjectsBtn.setAttribute("aria-expanded", willOpen ? "true" : "false");
        if (willOpen) {
          syncSavedProjectsOffset();
          renderSavedProjectsList();
          loadProjects();
        }
      });
    }
    if (els.closeProjectsBtn) {
      els.closeProjectsBtn.addEventListener("click", () => {
        if (els.savedProjectsStrip) els.savedProjectsStrip.classList.add("hidden");
        if (els.toggleProjectsBtn) els.toggleProjectsBtn.setAttribute("aria-expanded", "false");
      });
    }
    if (els.refreshProjectsBtn) els.refreshProjectsBtn.addEventListener("click", loadProjects);
    if (els.savedProjectsFilter) els.savedProjectsFilter.addEventListener("input", renderSavedProjectsList);
    if (els.toggleControlsBtn) {
      els.toggleControlsBtn.addEventListener("click", () => {
        const isClosed = !els.controlsDrawer || els.controlsDrawer.classList.contains("hidden");
        openControlsDrawer(isClosed);
      });
    }
    if (els.closeControlsBtn) els.closeControlsBtn.addEventListener("click", () => openControlsDrawer(false));
    if (els.controlsBackdrop) els.controlsBackdrop.addEventListener("click", () => openControlsDrawer(false));
    if (els.composerControlsLink) {
      els.composerControlsLink.addEventListener("click", () => {
        state.showAllControls = !state.showAllControls;
        if (state.showAllControls) state.sidebarOpen = true;
        syncEmergentSidebar();
      });
    }
    if (els.toggleShowAllControlsBtn) {
      els.toggleShowAllControlsBtn.addEventListener("click", () => {
        state.showAllControls = !state.showAllControls;
        syncEmergentSidebar();
      });
    }
    if (els.sidebarApplyBtn) els.sidebarApplyBtn.addEventListener("click", handleSidebarApplyChanges);
    if (els.sidebarResetBtn) els.sidebarResetBtn.addEventListener("click", handleSidebarReset);
    if (els.stageBuildCutBtn) {
      els.stageBuildCutBtn.addEventListener("click", () => {
        if (state.busy) return;
        appendUserMessage("Build Cricut cut files");
        executeAssistantTool("build_and_validate_shadowbox", { stage: "build" }, "Build Cricut cut files");
      });
    }

    // Holiday starter cards (direct binding + container delegation fallback)
    function handleStarterIdeaCardClick(card) {
      if (state.busy || !card) return;
      const ds = card.dataset || {};
      const getAttr = (k) => (typeof card.getAttribute === "function" ? card.getAttribute(k) : "") || "";
      const prompt = (ds.ideaPrompt || getAttr("data-idea-prompt") || "").trim();
      if (!prompt) return;
      const preset = ds.ideaPreset || getAttr("data-idea-preset") || "5x7";
      const frameRaw = ds.ideaFrame || getAttr("data-idea-frame") || "arch";
      const palRaw = ds.ideaPalette || getAttr("data-idea-palette") || "";
      const dims = SIZE_PRESETS[preset] || { w: 127.0, h: 177.8 };
      const palette = palRaw
        ? palRaw
            .split(",")
            .map((hx) => normalizeHex(hx))
            .filter(Boolean)
        : [];
      state.currentProject = null;
      state.selectedSampleId = null;
      clearUploadedFile(false);
      clearOptimizedPrompt();
      state.draftSpec = {
        ...defaultDraftSpec(),
        prompt,
        mode: "shadowbox_framed",
        size_preset: preset,
        w_mm: dims.w,
        h_mm: dims.h,
        frame_shape: frameRaw && frameRaw !== "none" ? frameRaw : null,
        filigree_style: "none",
        pack_theme: "Custom_72_Swatch",
        custom_palette: palette.length >= 2 ? palette : null,
      };
      syncControlsFromDraftSpec(state.draftSpec);
      renderSamplesGrid();
      handleChatSend(prompt);
    }

    $$(".idea-card").forEach((card) => {
      card._ideaCardBound = true;
      card.addEventListener("click", () => handleStarterIdeaCardClick(card));
    });
    if (els.starterIdeaChips) {
      els.starterIdeaChips.addEventListener("click", (e) => {
        const tgt = e && e.target;
        const card = tgt && typeof tgt.closest === "function" ? tgt.closest(".idea-card") : null;
        if (card && !card._ideaCardBound) handleStarterIdeaCardClick(card);
      });
    }

    // Chat composer (supports Queue while busy + Send Now / Cmd+Ctrl+Enter immediate steering;
    // also intercepts click on submit button so sandbox="allow-scripts" MCP iframes without allow-forms never block!)
    if (els.chatForm) {
      els.chatForm.addEventListener("submit", (e) => {
        e.preventDefault();
        if (state.busy) {
          enqueueUserMessage();
        } else {
          handleChatSend();
        }
      });
    }
    if (els.chatSendBtn) {
      els.chatSendBtn.addEventListener("click", (e) => {
        e.preventDefault();
        if (state.busy) {
          enqueueUserMessage();
        } else {
          handleChatSend();
        }
      });
    }
    if (els.chatInput) {
      els.chatInput.addEventListener("input", autoResizeChatInput);
      els.chatInput.addEventListener("keydown", (e) => {
        if (e.isComposing || e.keyCode === 229) return;
        if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
          e.preventDefault();
          sendImmediatelyAndSteer();
          return;
        }
        if (e.key === "Enter" && !e.shiftKey) {
          e.preventDefault();
          if (state.busy) {
            enqueueUserMessage();
          } else {
            handleChatSend();
          }
        }
      });
    }

    if (typeof document !== "undefined" && typeof document.addEventListener === "function") {
      document.addEventListener("keydown", (e) => {
        if (e.key !== "Escape" || e.defaultPrevented) return;
        if (instruments && typeof instruments.dismissTopOverlay === "function" && instruments.dismissTopOverlay()) {
          e.preventDefault();
          return;
        }
        if (state.activeSwapLayerIdx !== null) {
          state.activeSwapLayerIdx = null;
          renderSwatchesList(state.currentProject);
          e.preventDefault();
          return;
        }
        if (els.swatchPickerDrawer && !els.swatchPickerDrawer.classList.contains("hidden")) {
          els.swatchPickerDrawer.classList.add("hidden");
          if (els.toggleSwatchPickerBtn) els.toggleSwatchPickerBtn.setAttribute("aria-expanded", "false");
          e.preventDefault();
          return;
        }
        if (els.resumeDrawer && !els.resumeDrawer.classList.contains("hidden")) {
          state.activeResumeCheckpoint = null;
          els.resumeDrawer.classList.add("hidden");
          e.preventDefault();
          return;
        }
        if (els.cricutCutPanel && !els.cricutCutPanel.classList.contains("hidden")) {
          setCricutCutPanelOpen(false);
    state.cricutGoControlEnabled = false;
    resetCricutReadinessChecklist();
    renderCricutLayerVerification(null);
    renderCricutRecommendedMaterial(null, null);
          e.preventDefault();
          return;
        }
        if (els.savedProjectsStrip && !els.savedProjectsStrip.classList.contains("hidden")) {
          els.savedProjectsStrip.classList.add("hidden");
          if (els.toggleProjectsBtn) els.toggleProjectsBtn.setAttribute("aria-expanded", "false");
          e.preventDefault();
          return;
        }
        if (els.controlsDrawer && !els.controlsDrawer.classList.contains("hidden")) {
          openControlsDrawer(false);
          e.preventDefault();
          return;
        }
        if (instruments && typeof instruments.dismissInlinePanel === "function" && instruments.dismissInlinePanel()) {
          e.preventDefault();
        }
      });
    }
    if (els.chatSendNowBtn) {
      els.chatSendNowBtn.addEventListener("click", () => sendImmediatelyAndSteer());
    }
    if (els.chatAgentSendBtn) {
      els.chatAgentSendBtn.addEventListener("click", () => handleSendToHostAgent());
    }
    if (els.chatQueueClearBtn) {
      els.chatQueueClearBtn.addEventListener("click", () => clearMessageQueue());
    }
    if (els.toolTraceToggleBtn) {
      els.toolTraceToggleBtn.addEventListener("click", () => {
        state.traceExpanded = !state.traceExpanded;
        renderLiveTraceUi();
      });
    }
    if (els.chatUploadBtn && els.chatFileInput) {
      els.chatUploadBtn.addEventListener("click", () => els.chatFileInput.click());
      els.chatFileInput.addEventListener("change", () => {
        const f = els.chatFileInput.files && els.chatFileInput.files[0];
        if (f) handleChatImageUpload(f);
        els.chatFileInput.value = "";
      });
    }
    if (els.chatPane) {
      els.chatPane.addEventListener("dragover", (e) => {
        e.preventDefault();
        if (els.chatDropHint) els.chatDropHint.classList.remove("hidden");
      });
      els.chatPane.addEventListener("dragleave", (e) => {
        if (e.target === els.chatPane && els.chatDropHint) els.chatDropHint.classList.add("hidden");
      });
      els.chatPane.addEventListener("drop", (e) => {
        e.preventDefault();
        if (els.chatDropHint) els.chatDropHint.classList.add("hidden");
        const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
        if (f) handleChatImageUpload(f);
      });
    }
    if (els.progressCancelBtn) {
      els.progressCancelBtn.addEventListener("click", () => {
        abortActiveInFlightWork("Cancelled by user");
        state.activeTrace = null;
        setBusy(false);
      });
    }

    // Light-table quick actions & Visual stage tabs
    if (els.draftSketchBtn) {
      els.draftSketchBtn.addEventListener("click", () => {
        if (!state.draftSpec.prompt.trim()) {
          showToast("Describe your idea in the chat first (or click a holiday starter).", "info");
          safeFocus(els.chatInput);
          return;
        }
        appendUserMessage("Sketch a concept mockup");
        executeAssistantTool("generate_concept_mockup", { stage: "source" }, state.draftSpec.prompt);
      });
    }
    if (els.draftBuildBtn) {
      els.draftBuildBtn.addEventListener("click", () => {
        if (!state.draftSpec.prompt.trim()) {
          showToast("Describe your idea in the chat first (or click a holiday starter).", "info");
          safeFocus(els.chatInput);
          return;
        }
        appendUserMessage("Build full cut-ready shadow box");
        executeAssistantTool("build_and_validate_shadowbox", { stage: "build" }, state.draftSpec.prompt);
      });
    }
    $$("[data-preview-tab]").forEach((btn) => {
      btn.addEventListener("click", () => switchPreviewTab(btn.dataset.previewTab));
    });
    if (els.compareSplitBtn) {
      els.compareSplitBtn.addEventListener("click", () => {
        focusStageArtifact(state.focusedArtifactKey, !state.compareSplitMode);
      });
    }
    if (els.btnAutofixSevere) {
      els.btnAutofixSevere.addEventListener("click", handleAutoFixSevere);
    }

    // Layer Swatch Swapper bar
    if (els.discardLayerSwapsBtn) {
      els.discardLayerSwapsBtn.addEventListener("click", () => {
        state.pendingLayerSwaps = {};
        state.activeSwapLayerIdx = null;
        renderSwatchesList(state.currentProject);
      });
    }
    if (els.applyLayerSwapsBtn) els.applyLayerSwapsBtn.addEventListener("click", () => applyPendingLayerSwaps(false));
    if (els.recolorResetAllBtn) els.recolorResetAllBtn.addEventListener("click", () => applyPendingLayerSwaps(true));
    if (els.resetAllLayerColorsBtn) els.resetAllLayerColorsBtn.addEventListener("click", () => applyPendingLayerSwaps(true));

    // Cricut Bridge panel
    if (els.cricutRefreshStatusBtn) els.cricutRefreshStatusBtn.addEventListener("click", refreshCricutStatus);
    if (els.cricutLaunchBridgeBtn) els.cricutLaunchBridgeBtn.addEventListener("click", handleCricutLaunch);
    if (els.cricutExportLocalBtn) els.cricutExportLocalBtn.addEventListener("click", handleCricutExportLocal);
    if (els.cricutSendBtn) els.cricutSendBtn.addEventListener("click", handleCricutSend);
    if (els.cricutToggleCutPanelBtn) {
      els.cricutToggleCutPanelBtn.addEventListener("click", () => {
        const open = !els.cricutCutPanel || els.cricutCutPanel.classList.contains("hidden");
        setCricutCutPanelOpen(open);
      });
    }
    if (els.cricutCloseCutPanelBtn) els.cricutCloseCutPanelBtn.addEventListener("click", () => setCricutCutPanelOpen(false));
    $$(".cricut-mat-preset").forEach((btn) => {
      btn.addEventListener("click", () => handleCricutSelectMaterial(btn.dataset.cricutMaterial));
    });
    if (els.cricutApplyMaterialBtn) {
      els.cricutApplyMaterialBtn.addEventListener("click", () => {
        handleCricutSelectMaterial(els.cricutCustomMaterialInput && els.cricutCustomMaterialInput.value);
      });
    }
    if (els.cricutVerifyLayersBtn) {
      els.cricutVerifyLayersBtn.addEventListener("click", handleCricutVerifyLayers);
    }
    [els.cricutCheckMatLoaded, els.cricutCheckToolClamped, els.cricutCheckAreaClear].forEach((cb) => {
      if (cb) cb.addEventListener("change", syncCricutGoButtonState);
    });
    if (els.cricutActionGoBtn) els.cricutActionGoBtn.addEventListener("click", () => handleCricutMatAction("go"));
    if (els.cricutActionUnloadBtn) els.cricutActionUnloadBtn.addEventListener("click", () => handleCricutMatAction("unload"));
    if (els.cricutActionNextBtn) els.cricutActionNextBtn.addEventListener("click", () => handleCricutMatAction("next_mat"));
    if (els.cricutActionFinishBtn) els.cricutActionFinishBtn.addEventListener("click", () => handleCricutMatAction("finish"));

    // Power-user Studio Controls Drawer
    if (els.optimizePromptBtn) els.optimizePromptBtn.addEventListener("click", handleOptimizePrompt);
    if (els.closeOptimizedBtn) els.closeOptimizedBtn.addEventListener("click", clearOptimizedPrompt);
    if (els.promptInput) {
      els.promptInput.addEventListener("input", () => {
        clearOptimizedPrompt();
        readDraftSpecFromControls();
      });
    }
    if (els.modeSelect) {
      els.modeSelect.addEventListener("change", () => {
        clearOptimizedPrompt();
        readDraftSpecFromControls();
        recomputeDirtyControls("mode");
      });
    }
    if (els.bannerTextInput) {
      els.bannerTextInput.addEventListener("input", () => {
        clearOptimizedPrompt();
        readDraftSpecFromControls();
        recomputeDirtyControls("custom_text");
      });
    }
    [
      [els.sizeSelect, "size"],
      [els.frameSelect, "frame_shape"],
      [els.filigreeSelect, "filigree_style"],
      [els.packSelect, "palette"],
      [els.fontStyleSelect, "font_style"],
      [els.converterSelect, "adaptation_fidelity"],
      [els.enablePenAccentsToggle, "enable_pen_accents"],
      [els.mediumAutonomyToggle, null],
      [els.orchestrationRoundsSelect, null],
    ].forEach(([ctrl, key]) => {
      if (ctrl) {
        ctrl.addEventListener("change", () => {
          readDraftSpecFromControls();
          if (key) recomputeDirtyControls(key);
        });
      }
    });
    if (els.layersSlider) {
      els.layersSlider.addEventListener("input", () => {
        if (els.layersValue) els.layersValue.textContent = `${els.layersSlider.value} layers`;
        readDraftSpecFromControls();
        recomputeDirtyControls("layer_count");
      });
    }
    if (els.swarmPersonasSlider) {
      els.swarmPersonasSlider.addEventListener("input", () => {
        syncSwarmPersonaPills(els.swarmPersonasSlider.value);
        readDraftSpecFromControls();
      });
    }
    $$("[data-adaptation-latitude]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.draftSpec.adaptation_latitude = btn.dataset.adaptationLatitude;
        syncSegmentedGroup("[data-adaptation-latitude]", "adaptationLatitude", state.draftSpec.adaptation_latitude);
        recomputeDirtyControls("adaptation_fidelity");
      });
    });
    $$("[data-allow-multipiece]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mp = btn.dataset.allowMultipiece === "true";
        state.draftSpec.allow_multipiece_applique = mp;
        syncSegmentedGroup("[data-allow-multipiece]", "allowMultipiece", mp);
        if (!mp && state.draftSpec.lettering_mode === "applique_letters") {
          state.draftSpec.lettering_mode = "stencil_cutout";
          syncSegmentedGroup("[data-lettering-mode]", "letteringMode", "stencil_cutout");
        }
        syncLetteringModeAvailability(mp);
        recomputeDirtyControls("allow_multipiece_applique");
      });
    });
    $$("[data-style-profile]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.draftSpec.style_profile = btn.dataset.styleProfile || "classic";
        syncSegmentedGroup("[data-style-profile]", "styleProfile", state.draftSpec.style_profile);
        recomputeDirtyControls("style_profile");
      });
    });
    $$("[data-lettering-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.letteringMode || "stencil_cutout";
        if (mode === "applique_letters" && !state.draftSpec.allow_multipiece_applique) {
          showToast("Enable Multi-Piece Appliqué in Sheet Topology to unlock loose cut letters.", "info");
          return;
        }
        state.draftSpec.lettering_mode = mode;
        syncSegmentedGroup("[data-lettering-mode]", "letteringMode", mode);
        recomputeDirtyControls("lettering_mode");
      });
    });
    [els.downloadZipBtn, els.downloadSvgLink, els.downloadBlueprintLink, els.openArtifactFullLink, els.openBlueprintFullLink].forEach((linkEl) => {
      if (linkEl) {
        linkEl.addEventListener("click", (e) => {
          if (!IS_MCP_APP_HOST) return;
          const href = linkEl.getAttribute("href");
          if (href && href !== "#") {
            e.preventDefault();
            triggerMcpDownload(href);
          }
        });
      }
    });
    $$("[data-source-tab]").forEach((tab) => {
      tab.addEventListener("click", () => {
        const target = tab.dataset.sourceTab;
        state.sourceTab = target;
        $$("[data-source-tab]").forEach((t) => {
          const active = t.dataset.sourceTab === target;
          t.classList.toggle("active", active);
          t.setAttribute("aria-selected", active ? "true" : "false");
        });
        ["gallery", "upload", "gemini"].forEach((k) => {
          const p = $(`source-tab-${k}`);
          if (p) {
            p.classList.toggle("active", k === target);
            p.classList.toggle("hidden", k !== target);
          }
        });
      });
    });

    // Custom palette controls
    if (els.customHexPicker && els.customHexInput) {
      els.customHexPicker.addEventListener("input", () => {
        els.customHexInput.value = els.customHexPicker.value.toUpperCase();
      });
    }
    if (els.addCustomHexBtn) {
      els.addCustomHexBtn.addEventListener("click", () => {
        addCustomPaletteColor(els.customHexInput ? els.customHexInput.value : "");
      });
    }
    if (els.clearCustomPaletteBtn) {
      els.clearCustomPaletteBtn.addEventListener("click", () => {
        state.customPalette = [];
        state.draftSpec.custom_palette = null;
        state.draftSpec.palette_locked = false;
        state.draftSpec.palette_finishes = null;
        clearOptimizedPrompt();
        renderCustomPaletteChips();
        renderSwatchCatalogGrid();
        updateBriefSummaryAndLightTable();
        recomputeDirtyControls("palette");
      });
    }
    if (els.toggleSwatchPickerBtn && els.swatchPickerDrawer) {
      els.toggleSwatchPickerBtn.addEventListener("click", () => {
        const open = els.swatchPickerDrawer.classList.contains("hidden");
        els.swatchPickerDrawer.classList.toggle("hidden", !open);
        els.toggleSwatchPickerBtn.setAttribute("aria-expanded", open ? "true" : "false");
        if (open) renderSwatchCatalogGrid();
      });
    }
    if (els.swatchSearchInput) els.swatchSearchInput.addEventListener("input", renderSwatchCatalogGrid);

    // Drawer upload dropzone
    if (els.dropzone && els.fileInput) {
      els.dropzone.addEventListener("click", () => els.fileInput.click());
      els.fileInput.addEventListener("change", () => {
        if (els.fileInput.files && els.fileInput.files[0]) handleUploadedFile(els.fileInput.files[0]);
      });
    }
    if (els.clearUploadBtn) els.clearUploadBtn.addEventListener("click", () => clearUploadedFile(true));

    // Drawer form submit / reconvert / edit / resume (click/Enter intercepted for sandbox="allow-scripts" MCP safety)
    if (els.generateForm) {
      els.generateForm.addEventListener("submit", handleOneShotGenerateSubmit);
      els.generateForm.addEventListener("keydown", (e) => {
        if (e.isComposing || e.keyCode === 229) return;
        if (e.key === "Enter" && e.target && e.target.tagName === "INPUT") {
          e.preventDefault();
          if (e.target === els.customHexInput) {
            addCustomPaletteColor(els.customHexInput.value);
          }
        }
      });
    }
    if (els.generateBtn) {
      els.generateBtn.addEventListener("click", (e) => {
        e.preventDefault();
        handleOneShotGenerateSubmit(e);
      });
    }
    if (els.reconvertBtn) els.reconvertBtn.addEventListener("click", handleReconvert);
    if (els.editForm) els.editForm.addEventListener("submit", handleDirectEditSubmit);
    if (els.applyEditBtn) {
      els.applyEditBtn.addEventListener("click", (e) => {
        e.preventDefault();
        handleDirectEditSubmit(e);
      });
    }
    if (els.editPromptInput) {
      els.editPromptInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          handleDirectEditSubmit(e);
        }
      });
    }
    $$(".quick-pill").forEach((pill) => {
      pill.addEventListener("click", () => handleDirectEditSubmit(null, pill.dataset.editPrompt));
    });
    $$("[data-resume-trigger]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const ckpt = btn.dataset.resumeTrigger;
        state.activeResumeCheckpoint = ckpt;
        if (els.resumeNotesWrap) els.resumeNotesWrap.classList.toggle("hidden", ckpt !== "source");
        if (els.resumeDrawer) els.resumeDrawer.classList.remove("hidden");
      });
    });
    if (els.resumeCancelBtn) {
      els.resumeCancelBtn.addEventListener("click", () => {
        state.activeResumeCheckpoint = null;
        if (els.resumeDrawer) els.resumeDrawer.classList.add("hidden");
      });
    }
    if (els.resumeRunBtn) els.resumeRunBtn.addEventListener("click", handleRunResume);
  }

  /* ------------------------------------------------------------------
   * Boot
   * ------------------------------------------------------------------ */

  function initWorkbenchInstruments() {
    const mod = typeof window !== "undefined" ? window.VibeCutInstruments : null;
    if (!mod || typeof mod.createController !== "function") return;
    instruments = mod.createController({
      getCurrentProject: () => state.currentProject,
      getDraftSpec: () => state.draftSpec,
      getSwatchCatalog: () => state.swatchCatalog || [],
      getFocusedArtifactKey: () => state.focusedArtifactKey,
      getActiveTab: () => state.activePreviewTab,
      isCompareSplit: () => Boolean(state.compareSplitMode),
      hasDirtyControls: () => state.dirtyControls.size > 0,
      applyPendingSpecChanges: () => handleSidebarApplyChanges(),
      apiFetch: (url, opts) => apiFetch(url, opts),
      fetchArtifactText: (url, ver) => fetchArtifactText(url, ver),
      downloadSvgArtifact: async (url, fallbackFilename, rawSvgText) => {
        if (rawSvgText && typeof Blob !== "undefined" && typeof URL !== "undefined") {
          const blob = new Blob([rawSvgText], { type: "image/svg+xml;charset=utf-8" });
          const blobUrl = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = blobUrl;
          a.download = fallbackFilename || "vibecut_artifact.svg";
          document.body.appendChild(a);
          a.click();
          a.remove();
          setTimeout(() => URL.revokeObjectURL(blobUrl), 2000);
          return true;
        }
        const safeUrl = sanitizeSafeUrl(url);
        if (!safeUrl || !/^(?:blob:|\/(?!\/))/i.test(safeUrl)) return false;
        if (IS_MCP_APP_HOST) {
          await triggerMcpDownload(safeUrl, fallbackFilename || "vibecut_artifact.svg");
          return true;
        }
        const dlHref = withDownloadParam(safeUrl);
        if (!dlHref || dlHref === "#") return false;
        const a = document.createElement("a");
        a.href = dlHref;
        a.download = fallbackFilename || "vibecut_artifact.svg";
        document.body.appendChild(a);
        a.click();
        a.remove();
        return true;
      },
      quickRecolorMulti: (overridesMap) => {
        if (!overridesMap || typeof overridesMap !== "object") return;
        state.pendingLayerSwaps = { ...overridesMap };
        applyPendingLayerSwaps(false);
      },
      switchTab: (tabId) => switchPreviewTab(tabId),
      toast: (msg, kind) => showToast(msg, kind),
      openLightTablePreview: () => {
        state.lightTablePeekOpen = true;
        renderLivePaperSpecPreview(state.draftSpec);
        syncWorkspaceLayout();
      },
      toggleLightTablePeek: () => {
        state.lightTablePeekOpen = !state.lightTablePeekOpen;
        renderLivePaperSpecPreview(state.draftSpec);
        syncWorkspaceLayout();
      },
      patchDraftSpec: (patch, dirtyKey = null) => {
        const next = { ...state.draftSpec, ...(patch || {}) };
        if (patch && patch.size_preset && SIZE_PRESETS[patch.size_preset]) {
          next.w_mm = SIZE_PRESETS[patch.size_preset].w;
          next.h_mm = SIZE_PRESETS[patch.size_preset].h;
        }
        state.draftSpec = next;
        clearOptimizedPrompt();
        syncControlsFromDraftSpec(state.draftSpec);
        if (dirtyKey) recomputeDirtyControls(dirtyKey);
        if (IS_MCP_APP_HOST) {
          mcpUpdateModelContext([
            {
              type: "text",
              text: `Updated VibeCut Light-Table CraftSpec: ${formatBriefLine(state.draftSpec)}`,
              _meta: { "com.google.antigravity/ui": { label: formatBriefLine(state.draftSpec) } },
            },
          ]).catch(() => {});
        }
      },
      quickRecolorLayer: (layerIdx, hexColor) => {
        state.pendingLayerSwaps = { [layerIdx]: hexColor };
        applyPendingLayerSwaps(false);
      },
      saveRegionAnnotations: (projectId, pins, targetArtifact) =>
        apiFetch(`/api/projects/${encodeURIComponent(projectId)}/annotations`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ region_annotations: pins, target_artifact: targetArtifact }),
        }),
      syncHostContextForRegions: (pins, calloutUrl) => {
        if (!IS_MCP_APP_HOST) return;
        if (!Array.isArray(pins) || !pins.length) {
          mcpUpdateModelContext([]).catch(() => {});
          return;
        }
        const pid = state.currentProject && state.currentProject.project_id;
        const summary = pins
          .map((p) => `#${p.id} ${p.label} bbox_1000=[${p.bbox_1000.join(",")}]: "${p.comment || "highlighted"}"`)
          .join("; ");
        mcpUpdateModelContext([
          {
            type: "text",
            text: `VibeCut Spatial Region Highlights on ${pid || "draft"} (${calloutUrl || "region_callout.png"}): ${summary}. Pass both source.png and region_callout.png to Nano Banana (image-generator) for localized editing.`,
            _meta: {
              "com.google.antigravity/ui": {
                label: `${pins.length} Mockup Highlight${pins.length === 1 ? "" : "s"}`,
                description: summary,
              },
            },
          },
        ]).catch(() => {});
      },
      applyHighlightedRegionsWithNanoBanana: async (commentedPins) => {
        const msg = commentedPins
          .map((p) => `Highlighted Region #${p.id} (${p.label}): ${p.comment}`)
          .join(" · ");
        await handleChatSend(msg, commentedPins);
      },
      saveUiPrefs: (prefs) => {
        if (IS_MCP_APP_HOST) {
          mcpCallServerTool("vibecut_app_save_ui_prefs", prefs || {}).catch(() => {});
        }
      },
    });
    instruments.init();
  }

  function init() {
    if (IS_MCP_APP_HOST) {
      if (typeof document !== "undefined" && document.documentElement && document.documentElement.classList) {
        document.documentElement.classList.add("is-mcp-host");
      }
      if (els.mcpToggleChatDeckBtn) els.mcpToggleChatDeckBtn.classList.remove("hidden");
      state.lightTablePeekOpen = true;
      initMcpAppBridge().catch(() => {});
    }
    initThemeSync();
    initTopbarResizeSync();
    ensureExportVmPreflightCard();
    initWorkbenchInstruments();
    bindEvents();
    syncControlsFromDraftSpec(state.draftSpec);
    syncEmergentSidebar();
    loadHealth();
    loadSamples();
    loadProjects();
    loadSwatches();
  }

  init();
})();
