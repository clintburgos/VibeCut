---
name: vibecut
description: Conversational paper-craft studio skill for designing, auditing, and cutting Cricut Joy Xtra shadow boxes, LED lightboxes, and die-cut toppers using the VibeCut MCP App and zero-prior visual subagents.
---

# VibeCut Cardstock Studio Workflow

Use this skill whenever the user wants to design, preview, troubleshoot, or cut a layered cardstock craft (framed shadow box, backlit LED lightbox, cake topper, or ornament) on Cricut Joy Xtra.

## Single Source of Truth

- Geometry, peel-neck hardening, foam planning, Joy Xtra SVG compilation, `CriCanvas.wasm`, `VirtualCricutVM`, and Gates 11/12 live strictly in the VibeCut Python core wrapped by the `vibecut-studio` MCP server.
- All structured schemas (`DIRECTOR_PLAN_SCHEMA`, `BLIND_EYE_STEP1_SCHEMA`, `BLIND_EYE_STEP2B_SCHEMA`, `AESTHETIC_JUDGE_SCHEMA`) and prompt builders live once in `engine/ai_driver.py` (`AI_SCHEMAS`). Do not invent divergent schemas.

## End-to-End Studio Flow

1. **Open the Studio Light Table**:
   - Call `vibecut_open_studio` (or resume an existing `project_id`) so the user sees the interactive 2.5D/3D Light Table in `aux_pane` or `global`.
   - Keep initial control disclosure minimal; update parameters conversationally via `vibecut_create_or_update_draft` (honoring `palette_locked`, `palette_finishes`, `style_profile`, `font_style`, `lettering_mode`, and `max_layers` 6..16).
2. **Concept Artwork, Spatial Region Highlighting & Director Plan (Host / Ultra Quota)**:
   - Acquire or refine flat gouache concept artwork (`source.png`) via `image-generator` (Nano Banana) or user upload.
   - **Spatial Region Highlight & Comment (Native Nano Banana Visual Prompting)**: Whenever the user highlights an area on the Studio Light Table and comments on it, VibeCut persists `region_annotations.json` (`bbox_1000: [ymin, xmin, ymax, xmax]`) and renders `region_callout.png` (visual callout boxes `#1..#N` over dimmed context). Pass **both** `source.png` (or `adapted.png`) AND `region_callout.png` plus the numbered comments to `image-generator` so Nano Banana edits *only* the highlighted region while keeping unhighlighted areas intact and emitting zero annotation boxes in the output.
   - Invoke the `director` subagent (`agents/director.md`) to produce an `AdaptationPlan` JSON conforming to `DIRECTOR_PLAN_SCHEMA` and a flat palette-locked `adapted.png` plan when semantic adaptation is enabled.
   - Bind those local artifacts into the project via `vibecut_ingest_artwork`.
3. **Physical Compilation & Deterministic QA**:
   - Run `vibecut_compile_and_audit` to synthesize `LayerStack`, `MatFrame`, `PeelIntegrity`, `AssemblyGuide`, `CricutExporter`, `CriCanvas.wasm`, `VirtualCricutVM`, and Gates 11/12.
   - Use `vibecut_recolor_or_resume` for fast swatch overrides or checkpoint resumes (`source` / `adapted` / `layers`).
4. **Zero-Prior Visual Audit**:
   - Step 1: Invoke `blind-eye-judge` (`agents/blind-eye-judge.md`) with **ONLY** the paths to `preview_25d.png` and unlabeled focal crops (`tools: [read_file]`). Never pass the user prompt or expected text in Step 1.
   - Step 2B + Aesthetic Judge: Evaluate targeted heroes/typography/symmetry (`BLIND_EYE_STEP2B_SCHEMA`) and invoke `aesthetic-judge` (`agents/aesthetic-judge.md`, `AESTHETIC_JUDGE_SCHEMA`) on `preview_25d.png` + `layer_contact_sheet.png`.
   - Persist both verdicts cleanly through `vibecut_submit_visual_audit` (which updates `severe_defects` and `ready_to_cut`).
5. **Safe Export & Design Space Bridge**:
   - Call `vibecut_export_or_send_cricut` for local ZIP/SVG export or Design Space upload (`:9222`).
   - Hard guardrails: never pass `force=True` on severe defects or execute any `:9222` bridge action (`launch_bridge`, `send_to_design_space`, `select_material`, `mat_action`) without explicit `confirmed_by_user=True` from the user. Never trigger physical machine **Go** automatically.
