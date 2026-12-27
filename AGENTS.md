# Cardstock Studio — Agent Guide

Concise architectural contract for humans and coding agents working in Cardstock Studio.

## 1. Module Responsibilities (One Sentence Each)

- [`contracts.py`](contracts.py): Pure-stdlib DTOs, physical Cricut Joy Xtra limits, swatch/pen catalogs, and validation helpers shared by every layer.
- [`concepts/prompt_brief.py`](concepts/prompt_brief.py) (`PromptBrief`): Parses prompts/edits, optimizes cardstock phrasing, and acquires source artwork without touching geometry or export.
- [`concepts/scene_adapter.py`](concepts/scene_adapter.py) (`SceneAdapter`): Adapts source imagery into an aspect-matched `AdaptationPlan` and flat-swatch `adapted_rgb`, exposing swarm critique and capability probing.
- [`concepts/layer_stack.py`](concepts/layer_stack.py) (`LayerStack`): Manages ordered cardstock masks, swatches, banners/eyelets, hybrid CSG plane synthesis, and cubic SVG path conversion.
- [`concepts/mat_frame.py`](concepts/mat_frame.py) (`MatFrame`): Builds shadowbox/LED aperture frames, registration pinholes, symmetrical filigree, and frame geometry vectors.
- [`concepts/peel_integrity.py`](concepts/peel_integrity.py) (`PeelIntegrity`): Hardens masks against mat-peel tears, prunes ghost layers, patches SVG fractures, and emits stack physics advisories.
- [`concepts/assembly_guide.py`](concepts/assembly_guide.py) (`AssemblyGuide`): Plans human-placeable foam tape, renders 2.5D/3D previews and assembly blueprints, estimates BOM, and emits foam advisories.
- [`concepts/cricut_exporter.py`](concepts/cricut_exporter.py) (`CricutExporter`): Compiles 1:1 Joy Xtra SVGs, enforces drag-blade cut budgets, emits cut advisories, and packages downloadable ZIP bundles.
- [`concepts/quality_gate.py`](concepts/quality_gate.py) (`QualityGate`): Enforces the 10-point physical manufacturing certification gate and `CriCanvas.wasm` audit.
- [`syncs/engine.py`](syncs/engine.py) & [`syncs/studio_syncs.py`](syncs/studio_syncs.py) (`SyncBus` / `STUDIO_BUS`): Mediates all cross-concept control flow declaratively through 30 pure `SyncRule` transitions.
- [`engine/orchestrator.py`](engine/orchestrator.py) (`Orchestrator`): Executes `STUDIO_BUS`, snapshots monotonic best baselines, runs hybrid millimeter CSG upgrades, and coordinates deterministic advisors plus LLM swarm rounds.
- [`engine/maker_suite.py`](engine/maker_suite.py) (`MakerSuite`): Coordinates Stash Shield test coupons/trim guides, Heirloom `L00` backplates/inlays, Gentle-Hands ergonomics/time budgets, and `Tsuri` heatmaps/registration jigs.
- [`engine/stash_test_coupon.py`](engine/stash_test_coupon.py): Compiles `20×20 mm` Joy Xtra sacrificial test-cut coupons and computes `8.5×11"` US Letter `0.25"` guillotine trim and offcut nesting guides.
- [`engine/heirloom_and_inlay.py`](engine/heirloom_and_inlay.py): Augments `L00` rear backplates with `0.40 mm` Joy Pen dedication colophons and `4-corner` keepsake tuck-slots, and welds single-piece personal silhouette inlays onto foreground masks.
- [`engine/ergonomics_and_time_budget.py`](engine/ergonomics_and_time_budget.py): Enforces Gentle-Hands (`>= 1.60 mm` necks, `<= 8` high-`ΔL*` strata) accessibility and models end-to-end kitchen-table evening session time budgets (`30/45/60 min`).
- [`engine/tsuri_heatmap_and_jig.py`](engine/tsuri_heatmap_and_jig.py): Computes morphological `Tsuri` bridge stress heatmaps for `1:1` Joy Xtra SVGs and compiles `0.000 mm` calibrated `90°` corner registration stacking jigs.
- [`engine/cricut_bridge.py`](engine/cricut_bridge.py) (`CricutDesignSpaceBridge`): Orchestrates sanctioned `:9222` loopback Design Space SVG ingestion, phase-aware layer verification, material selection, and 3-point human-confirmed mat actions.
- [`vendor/py/svg_design_space_validator.py`](vendor/py/svg_design_space_validator.py): Enforces Design Space `L00..LNN` import ordering, unlocked layer hex separation, `*_Cut`-before-`*_Pen_*` group topology, and `cricut:*` schema invariants.
- [`vendor/py/object_native_amodal.py`](vendor/py/object_native_amodal.py): Completes occluded higher-Z support regions into whole constructive backing silhouettes (`0.45 mm` setback) while keeping true lower-Z see-through apertures open.

## 2. Isolation Rules (`qa/check_architecture.py`)

All 7 checks must pass before merging:

1. **Contracts purity**: `contracts.py` imports only stdlib—no third-party, `vendor`, or `sys.path` mutations.
2. **Concept purity**: Concepts never import other concepts, `syncs`, `engine`, `server`, or `web`, and never mutate `sys.path`.
3. **Sync purity**: `syncs/` imports zero `numpy`, `cv2`, `PIL`, `scipy`, `shapely`, or `vendor`.
4. **Vendor hygiene**: Zero `sys.path` mutations across runtime packages.
5. **Vendor AST boundaries**: No dead legacy modules; no function-local vendor imports outside the 14-file `_LOCAL_IMPORT_DEBT` allowlist.
6. **No temporary-path coupling**: No hardcoded temporary directory paths, scratch folders, or `gettempdir(` calls in core packages.
7. **Runtime isolation**: Subprocess import probes verify none of the 8 concepts or `server.app` pull cross-domain vendor monoliths at import time.

## 3. Physical Cardstock & Cricut Joy Xtra Invariants

- **Cut envelope**: `JOY_XTRA_MAX_W_MM = 208.13`, `JOY_XTRA_MAX_H_MM = 271.63` (`590.0 × 770.0 pt`), `SVG_MAX_KB = 650.0`, `CUT_TIME_MAX_MIN = 35.0`, `BLADE_LIFTS_MAX = 1200`.
- **Peel necks & object-native backing**: Structural necks stay `>= 1.0 mm` to survive mat peel; `semantic_adaptation` synthesizes whole amodal backing silhouettes (`0.45 mm` anti-peek setback) under higher-Z overlays while cutting open true lower-Z apertures; `QualityGate` checks `max_pieces == 1` on non-banner sheets unless explicit appliqué or amodal subpart metadata applies.
- **Design Space SVG import fidelity**: Top-level layers emit sequential `L00..LNN` IDs (`cricut:displayName`), disambiguate colliding unlocked cut hexes (preserving `palette_locked=True` and `4×4"` monochrome packing), and place `*_Cut` before `*_Pen_*` inside `*_PenGroup`.
- **Foam spacers**: Perimeter strips `>= 3.0 mm` wide and anti-spin pads `>= 4.0 × 4.0 mm`; zero interior micro-dots in backlit windows or framed shadowboxes.
- **Scale accuracy**: `CriCanvas.wasm` audit targets `0.000 mm` scale error (hard ceiling `SCALE_ERR_MAX_MM = 0.05 mm`).
- **Joy Fine-Point Pen**: Snap `Draw` paths to the 31 `JOY_XTRA_FINE_PENS` hexes with exact stroke `1.1338582677165354pt` (`0.40 mm` IEEE-754).
- **Physical safety**: `send_svg_to_design_space` and `select_material_and_continue` on the `:9222` CDP bridge must **never** trigger physical **Go**; `trigger_mat_action("go")` via `/api/cricut/mat-action` requires strict `confirmed_by_user=True`, `mat_readiness_confirmed=True`, all 3 `readiness_checklist` flags (`mat_loaded`, `tool_clamped`, `area_clear`), verified material/layers, and zero blocking modals.

## 4. Gemini 4 Tiering, API Keys & Safe Logging

- **Reasoning / vision tier**: `gemini-4-neon` → `gemini-4-carbon` → `gemini-4-helium` → `gemini-4-hydrogen` (with Gemini 3.x / 2.5 fallbacks). Fast vision prefers `gemini-4-helium` → `gemini-4-hydrogen` → `gemini-4-carbon`.
- **Image realization tier**: `gemini-nano-banana-3` → `gemini-3.1-flash-image` → `gemini-3-pro-image` → `gemini-2.5-flash-image`.
- **Omni / Live caveat**: Omni models (e.g. `gemini-omni-1.2-flash`) target `/v1beta/interactions` rather than `:generateContent`; `detect_gemini_capabilities` flags them as `interactions_api_v1beta_only_not_generateContent`.
- **Key resolution**: `resolve_env_gemini_api_key(explicit_key)` checks `explicit_key` → `GEMINI_API_KEY` → `GOOGLE_API_KEY`. `run.sh` loads missing keys from interactive login `zsh` via sentinel extraction.
- **Safe logging**: `GeminiSourcePayload.api_key` uses `repr=False`. Never print, log, persist, or commit API key values.

## 5. Common Pitfalls

- **Checkpoint rollback**: There is no `/revert` HTTP route; roll back and re-run through `POST /api/projects/{id}/resume` with `resume_from` in `("source", "adapted", "layers")`.
- **Legacy default**: `CraftSpec` defaults to `converter_id="semantic_adaptation"`, while `CraftSpec.from_dict()` maps missing legacy `converter_id` to `"v8_peel_hardened"`.
- **Non-API static shadowing**: Keep `NonApiMount` in `server/app.py` so static SPA assets never shadow `/api/*`.
- **Don't hand-edit `vendor/py/` imports inside functions**: Add top-level imports or stay within `_LOCAL_IMPORT_DEBT`.

## 6. Verification Checklist

```bash
.venv/bin/python3 qa/check_architecture.py
node --check web/app.js
.venv/bin/python3 -u qa/fuzz_studio_and_geometry.py --quick
.venv/bin/python3 -u qa/fuzz_maker_suite.py --quick
.venv/bin/python3 -u qa/fuzz_ui_and_mcp_app.py --quick
.venv/bin/python3 -u qa/fuzz_cross_feature_interactions.py --quick
.venv/bin/python3 -u qa/test_cricut_ds_import_validation.py
.venv/bin/python3 -u qa/test_cricut_bridge_automation.py
.venv/bin/python3 -u qa/test_object_native_amodal.py
.venv/bin/python3 -u qa/smoke_test.py
.venv/bin/python3 -u qa/test_custom_colors_and_finishes_e2e.py
.venv/bin/python3 -u qa/test_chat_studio_ux.py
.venv/bin/python3 -u qa/test_ui_e2e_and_goldens.py
.venv/bin/python3 -u qa/test_iterative_flows_e2e.py --live
```

Pass `--soak --seed <N>` to any `qa/fuzz_*.py` suite for deep deterministic multi-seed soak verification.
