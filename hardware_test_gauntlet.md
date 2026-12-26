# 6:00 AM Cricut Joy Xtra Hardware Test Gauntlet — Wave 3 & Contour-Relief Edition

Low-waste, staged physical validation (`0 → 1 → 6 → 10+` sheets) from zero-paper Design Space preflight to cutting **5×7" A7 Holiday Shadow Boxes**, **LED Lightboxes**, and our **8×8" 15-Layer Contour-Relief Flagship**. Every cut SVG below is `CriCanvas.wasm` `0.000 mm` scale-locked, `100%` inner-holes-first, mid-edge seamed, cut-only (`pen=0`), and `VirtualCricutVM` certified (`0` errors). All Stage 2–3 crafts and Stage 4 `03/06/08/12/13` are `10/10 QA PASS` (`ready_to_cut=True`); flagship `#23` is included as a `0` VM-error / `0.000 mm` WASM / `Gate 11 PASS` build from pre-bevel-fix `flagship_8x8_aurora_cabin` (`9/10` manifest before `assembly_guide_v2.py` bevel-overhang fix).

---

## 1. Quick-Start Workbench Setup (2 min)

- **Machine & Mat:** Cricut Joy Xtra + **8.5×12" LightGrip (Blue) mat** (strongly recommended for 65 lb / 80 lb solid-core cardstock). Clean the Fine-Point Blade tip by stabbing a foil ball 10× and slide the white rubber star wheels evenly outward away from dense filigree.
- **Supplies:** 8.5×11" 65 lb or 80 lb solid-core matte cardstock, 3.0 mm wide × 0.8 mm thick double-sided foam tape (plus 4×4 mm mini squares; `2.0 mm` zone spacers + double-sided adhesive sheets for `#23` contour-relief flush sub-stacks), PVA / precision tacky glue, brayer & scraper, digital calipers (or mm ruler), and two 1.8–2.0 mm round toothpicks.
- **Live Atelier Studio:** The **Chat-First Paper-Craft Studio Assistant** runs at `http://127.0.0.1:8765` with starter cards, live `VirtualCricutVM` trust badges, and the `:9222` Design Space dry-run bridge (**never** clicks physical **Go**).

> [!CAUTION]
> **Avoid fresh StandardGrip (Green) mats on 65 lb cardstock** — high tack tears `< 1.5 mm` bridges during removal. **Golden Peel Rule:** Always flip the mat **face-down** on a flat table and curl the mat gently away from the flat cardstock; **NEVER** pull cardstock upward off the mat.

---

## 2. Staged Physical Cut Gauntlet (Stages 0 → 4)

### Stage 0 — Zero-Paper Design Space Preflight (~3 min · 0 sheets)

1. Upload [stage1_joy_xtra_calibration_coupon.svg](hardware_gauntlet/stage1_joy_xtra_calibration_coupon.svg) into Cricut Design Space (or click **Send to Design Space (Dry-Run)** at `http://127.0.0.1:8765` over the `:9222` CDP bridge).
2. Confirm exact imported dimensions **`4.00" × 4.00"` (`101.6 × 101.6 mm`)** as a single **Basic Cut** compound layer.
3. Click **Make It → On Mat (8.5 × 11 in)** and verify the mat preview centers cleanly with `>= 6 mm` roller margin and zero incompatibility warnings. **Do NOT click Go** until the brayered scrap sheet is loaded.

### Stage 1 — 4"×4" Calibration & Torture Coupon (~3 min · 1 scrap 65 lb sheet)

![Stage 1 Cricut Joy Xtra 4x4 Calibration & Torture Coupon](hardware_gauntlet/stage1_joy_xtra_calibration_coupon_preview.png)

- **Cut-Only (Default):** [stage1_joy_xtra_calibration_coupon.svg](hardware_gauntlet/stage1_joy_xtra_calibration_coupon.svg) — `101.6 × 101.6 mm`, `1` mat, `31` inner holes → `1` outer frame, `59` lifts, `1.7 min`, `0.000 mm` WASM, **VM `97.0`** (`0` err, `1` intentional `30°` warning).
- **Optional Pen-Registration Variant:** [stage1_joy_xtra_calibration_coupon_with_pen.svg](hardware_gauntlet/stage1_joy_xtra_calibration_coupon_with_pen.svg) — adds an `AttachedGraphic` `#000101` Black (`0.40 mm`) Joy Fine-Point Pen layer (`VM 97.0`, `0` err, `0.000 mm` WASM) to measure single-clamp Draw→Cut swap drift.
- **7 Diagnostic Zones:**
  - **Z1 (Scale Frame):** Dual-datum `100.0 mm` caliper frame (`101.6 mm / 4.000"` outer datum tabs) + `50.0 mm` edge V-notches.
  - **Z2 (Peel-Neck Ladder):** `0.8` & `1.0 mm` cantilevers plus `1.2`, `1.5`, and `2.0 mm` bridges — finds your paper/mat fracture floor.
  - **Z3 (Swivel-Blade Tear Darts):** `30°`, `45°`, `60°`, and `90°` acute apexes alternating X/Y axes — reveals 45° drag-knife fiber chew.
  - **Z4 (Window Cutout Grid):** `2`, `3`, and `4 mm` arched & rectangular windows — checks clean weed release without chad snags.
  - **Z5 (Eyelet & Pinholes):** `Ø3.2 mm` ornament bore (`1.8 mm` solid rim) + two `Ø1.8 mm` corner pinholes `(4.8, 4.8)` / `(96.8, 96.8)` for toothpick alignment.
  - **Z6 (Typography & Spline):** `"JOY 2026"` cut-only stencil lettering + `2.6 mm` cubic S-curve ribbon — validates inner-first cuts & curve smoothness.
  - **Z7 (Pen Targets & Vernier):** Three `Ø6.0 mm` cut bores paired (in the `_with_pen` SVG) with `Ø8.4 mm` Black pen rings (`1.2 mm` radial gap) + `10 mm` vernier rule.

### Stage 2 — Fast Compact Die-Cut + Cut-Only Typography (~7 min)

Pick **one** fast Wave-3 starter to confirm real inner-first cuts on multi-piece letters, mat consolidation, and `FLAT_GLUE` appliqué placement:

| Starter Project | Size & Mode | L / M | Cut Time | VM | Ready Files (`stage2_compact_diecut/`) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **10 Castle Cake Topper** (`"HAPPY 7TH!"` · `storybook_display`, Wave 3 `PASS`) | `92.8 × 114.4 mm`<br>`diecut_cake_topper` (`proj_w2_10_castle`) | `8L / 7M` | `7.4 min` | **`94.0`** (`0` err, `2` warn) | [10_castle_cake_topper.svg](hardware_gauntlet/stage2_compact_diecut/10_castle_cake_topper.svg) · `10_castle_cake_topper_bundle.zip`<br>[10_castle_cake_topper_CRICUT_INSTRUCTIONS.txt](hardware_gauntlet/stage2_compact_diecut/10_castle_cake_topper_CRICUT_INSTRUCTIONS.txt) · [10_castle_cake_topper_assembly_blueprint.png](hardware_gauntlet/stage2_compact_diecut/10_castle_cake_topper_assembly_blueprint.png) |
| **15 Retro Camper Ornament** (`"ROAD TRIP"` · `retro_rounded`, Wave 3 `PASS`) | `82.8 × 97.8 mm`<br>`diecut_ornament` (`proj_w2_15_camper`) | `8L / 7M` | `6.6 min` | **`100.0`** (`0` err) | [15_retro_camper_ornament.svg](hardware_gauntlet/stage2_compact_diecut/15_retro_camper_ornament.svg) · `15_retro_camper_ornament_bundle.zip`<br>[15_retro_camper_ornament_CRICUT_INSTRUCTIONS.txt](hardware_gauntlet/stage2_compact_diecut/15_retro_camper_ornament_CRICUT_INSTRUCTIONS.txt) · [15_retro_camper_ornament_assembly_blueprint.png](hardware_gauntlet/stage2_compact_diecut/15_retro_camper_ornament_assembly_blueprint.png) |

### Stage 3 — 5×7" A7 Christmas Card Shadow Box & LED Cut (`stage3_holiday_christmas_cards/`)

All **7** gauntlet cards are exact A7 **`127.0 × 177.8 mm` (`5×7"`)**, **`10/10 QA PASS`** (`ready_to_cut=True`), `CriCanvas.wasm` `0.000 mm`, inner-holes-first (`100%`), cut-only (`pen=0`), and **`0` VM errors**:

| # | 5×7" Christmas Card / Lantern | Mode & Status | L / M | Cut Time | VM | Ready Files (`stage3_holiday_christmas_cards/`) |
| :-: | :--- | :--- | :---: | :---: | :---: | :--- |
| **16** | **Fireplace & Stockings** | `shadowbox_framed` · **`PASS` (`2af388`)**<br>*(Gate 11 `True`, `0` defects, `1_depth=True`, BE `8.5`, Aes `5.80`)* | `10L / 10M` | `10.8 min` | **`97.0`** (`0` err) | [16_fireplace_stockings.svg](hardware_gauntlet/stage3_holiday_christmas_cards/16_fireplace_stockings.svg) · `16_fireplace_stockings_bundle.zip`<br>[16_fireplace_stockings_CRICUT_INSTRUCTIONS.txt](hardware_gauntlet/stage3_holiday_christmas_cards/16_fireplace_stockings_CRICUT_INSTRUCTIONS.txt) · [16_fireplace_stockings_assembly_blueprint.png](hardware_gauntlet/stage3_holiday_christmas_cards/16_fireplace_stockings_assembly_blueprint.png) |
| **17** | **Nutcracker & Tree** | `shadowbox_framed` · **`PASS` (`a1956a`)**<br>*(Gate 11 `True`, `0` defects, BE `8.2`, Aes `6.31`)* | `10L / 10M` | `10.6 min` | **`100.0`** (`0` err) | [17_nutcracker_tree.svg](hardware_gauntlet/stage3_holiday_christmas_cards/17_nutcracker_tree.svg) · `17_nutcracker_tree_bundle.zip`<br>[17_nutcracker_tree_CRICUT_INSTRUCTIONS.txt](hardware_gauntlet/stage3_holiday_christmas_cards/17_nutcracker_tree_CRICUT_INSTRUCTIONS.txt) · [17_nutcracker_tree_assembly_blueprint.png](hardware_gauntlet/stage3_holiday_christmas_cards/17_nutcracker_tree_assembly_blueprint.png) |
| **18** | **Cardinal & Holly Wreath** | `shadowbox_framed` · **`PASS` (`01e985`)**<br>*(Gate 11 `True`, `0` defects, `1_depth=True`, BE `8.4`, Aes `6.69`)* | `10L / 10M` | `10.6 min` | **`100.0`** (`0` err) | [18_cardinal_wreath.svg](hardware_gauntlet/stage3_holiday_christmas_cards/18_cardinal_wreath.svg) · `18_cardinal_wreath_bundle.zip`<br>[18_cardinal_wreath_CRICUT_INSTRUCTIONS.txt](hardware_gauntlet/stage3_holiday_christmas_cards/18_cardinal_wreath_CRICUT_INSTRUCTIONS.txt) · [18_cardinal_wreath_assembly_blueprint.png](hardware_gauntlet/stage3_holiday_christmas_cards/18_cardinal_wreath_assembly_blueprint.png) |
| **19** | **Village & Candles LED** | `led_lightbox` · warm backlit snowy village | `8L / 8M` | `11.4 min` | **`100.0`** (`0` err) | [19_village_candles_led.svg](hardware_gauntlet/stage3_holiday_christmas_cards/19_village_candles_led.svg) · `19_village_candles_led_bundle.zip`<br>[19_village_candles_led_CRICUT_INSTRUCTIONS.txt](hardware_gauntlet/stage3_holiday_christmas_cards/19_village_candles_led_CRICUT_INSTRUCTIONS.txt) · [19_village_candles_led_assembly_blueprint.png](hardware_gauntlet/stage3_holiday_christmas_cards/19_village_candles_led_assembly_blueprint.png) |
| **20** | **Merry Christmas Baubles** | `shadowbox_framed` · **`PASS` (`102205`)**<br>*(Gate 11 & 12 `True`, `"MERRY CHRISTMAS"`, `0` defects, BE `8.5`, Aes `6.22`)* | `10L / 9M` | `10.1 min` | **`100.0`** (`0` err) | [20_merry_christmas_baubles.svg](hardware_gauntlet/stage3_holiday_christmas_cards/20_merry_christmas_baubles.svg) · `20_merry_christmas_baubles_bundle.zip`<br>[20_merry_christmas_baubles_CRICUT_INSTRUCTIONS.txt](hardware_gauntlet/stage3_holiday_christmas_cards/20_merry_christmas_baubles_CRICUT_INSTRUCTIONS.txt) · [20_merry_christmas_baubles_assembly_blueprint.png](hardware_gauntlet/stage3_holiday_christmas_cards/20_merry_christmas_baubles_assembly_blueprint.png) |
| **21** | **Sleigh & Reindeer (`"BELIEVE"`)** **NEW** | `shadowbox_framed` · **Wave 3 `PASS` (`hol_21_sleigh_reindeer_r3`)**<br>*(Gate 11 & 12 `True`, `classic_serif`, BE `7.6`, Aes `5.97`, Order `0.987`)* | `12L / 11M` | `12.0 min` | **`100.0`** (`0` err) | [21_sleigh_reindeer_believe.svg](hardware_gauntlet/stage3_holiday_christmas_cards/21_sleigh_reindeer_believe.svg) · `21_sleigh_reindeer_believe_bundle.zip`<br>[21_sleigh_reindeer_believe_CRICUT_INSTRUCTIONS.txt](hardware_gauntlet/stage3_holiday_christmas_cards/21_sleigh_reindeer_believe_CRICUT_INSTRUCTIONS.txt) · [21_sleigh_reindeer_believe_assembly_blueprint.png](hardware_gauntlet/stage3_holiday_christmas_cards/21_sleigh_reindeer_believe_assembly_blueprint.png) |
| **22** | **Winter Gingerbread Lantern** **NEW** | `led_lightbox` · **Wave 3 `PASS` (`hol_22_winter_gingerbread_lantern`)**<br>*(warm monochrome arch LED, BE `7.5`, Aes `5.48`, Order `1.000`)* | `8L / 8M` | `11.0 min` | **`100.0`** (`0` err) | [22_winter_gingerbread_lantern.svg](hardware_gauntlet/stage3_holiday_christmas_cards/22_winter_gingerbread_lantern.svg) · `22_winter_gingerbread_lantern_bundle.zip`<br>[22_winter_gingerbread_lantern_CRICUT_INSTRUCTIONS.txt](hardware_gauntlet/stage3_holiday_christmas_cards/22_winter_gingerbread_lantern_CRICUT_INSTRUCTIONS.txt) · [22_winter_gingerbread_lantern_assembly_blueprint.png](hardware_gauntlet/stage3_holiday_christmas_cards/22_winter_gingerbread_lantern_assembly_blueprint.png) |

> [!TIP]
> **Scrap-Sheet Pressure Lock:** Before loading colored cardstock, cut **one detailed interior mat** on a scrap 65 lb sheet to dial in **Light Cardstock (65 lb)** vs **Medium Cardstock (80 lb)** (or **Cardstock for Intricate Cuts** / 2× lower-pressure pass). Remember each `assembly_blueprint.png` shows the **horizontally mirrored back** of every layer — flip cutouts face-down left-to-right when applying foam strips.

### Stage 4 — Flagship Intricate Multi-Mat & Contour-Relief Showcase (`stage4_flagship_shadowboxes/`)

Step up to our top **5** classic `VirtualCricutVM` + Blind-Eye (`BE`) champions plus our **Wave 3 15-Layer `8×8"` Contour-Relief Flagship (`#23`)**:

| # | Flagship Champion | Size & Mode | L / M | Cut Time | VM · BE | Ready Files (`stage4_flagship_shadowboxes/`) |
| :-: | :--- | :--- | :---: | :---: | :---: | :--- |
| **03** | **Howling Wolf Moon** | `6×6"` (`152.4 mm`) `shadowbox_framed` | `10L / 10M` | `12.9 min` | **VM `94.0`** · **BE `9.0`** | [03_howling_wolf_moon.svg](hardware_gauntlet/stage4_flagship_shadowboxes/03_howling_wolf_moon.svg) · `03_howling_wolf_moon_bundle.zip`<br>[03_howling_wolf_moon_CRICUT_INSTRUCTIONS.txt](hardware_gauntlet/stage4_flagship_shadowboxes/03_howling_wolf_moon_CRICUT_INSTRUCTIONS.txt) · [03_howling_wolf_moon_assembly_blueprint.png](hardware_gauntlet/stage4_flagship_shadowboxes/03_howling_wolf_moon_assembly_blueprint.png) |
| **06** | **Stained-Glass Owl** | `4"` (`101.6 × 92.4 mm`) `diecut_ornament` | `6L / 6M` | `10.2 min` | **VM `100.0`** · `0` confetti | [06_stained_glass_owl.svg](hardware_gauntlet/stage4_flagship_shadowboxes/06_stained_glass_owl.svg) · `06_stained_glass_owl_bundle.zip`<br>[06_stained_glass_owl_CRICUT_INSTRUCTIONS.txt](hardware_gauntlet/stage4_flagship_shadowboxes/06_stained_glass_owl_CRICUT_INSTRUCTIONS.txt) · [06_stained_glass_owl_assembly_blueprint.png](hardware_gauntlet/stage4_flagship_shadowboxes/06_stained_glass_owl_assembly_blueprint.png) |
| **08** | **Botanical Hummingbird** | `5×7"` (`127.0 × 177.8 mm`) `shadowbox_framed` | `9L / 9M` | `12.1 min` | **VM `100.0`** · **BE `8.5`** | [08_botanical_hummingbird.svg](hardware_gauntlet/stage4_flagship_shadowboxes/08_botanical_hummingbird.svg) · `08_botanical_hummingbird_bundle.zip`<br>[08_botanical_hummingbird_CRICUT_INSTRUCTIONS.txt](hardware_gauntlet/stage4_flagship_shadowboxes/08_botanical_hummingbird_CRICUT_INSTRUCTIONS.txt) · [08_botanical_hummingbird_assembly_blueprint.png](hardware_gauntlet/stage4_flagship_shadowboxes/08_botanical_hummingbird_assembly_blueprint.png) |
| **12** | **Koi Pond Mandala** | `6×6"` (`152.4 mm`) `shadowbox_framed` | `9L / 9M` | `10.6 min` | **VM `97.0`** · **BE `8.5`** | [12_koi_pond_mandala.svg](hardware_gauntlet/stage4_flagship_shadowboxes/12_koi_pond_mandala.svg) · `12_koi_pond_mandala_bundle.zip`<br>[12_koi_pond_mandala_CRICUT_INSTRUCTIONS.txt](hardware_gauntlet/stage4_flagship_shadowboxes/12_koi_pond_mandala_CRICUT_INSTRUCTIONS.txt) · [12_koi_pond_mandala_assembly_blueprint.png](hardware_gauntlet/stage4_flagship_shadowboxes/12_koi_pond_mandala_assembly_blueprint.png) |
| **13** | **Canyon Hot Air Balloons** | `5×7"` (`127.0 × 177.8 mm`) `shadowbox_framed` · **`PASS` (`d68f96`)** | `8L / 8M` | `9.9 min` | **VM `100.0`** · **BE `6.5`** | [13_canyon_hot_air_balloons.svg](hardware_gauntlet/stage4_flagship_shadowboxes/13_canyon_hot_air_balloons.svg) · `13_canyon_hot_air_balloons_bundle.zip`<br>[13_canyon_hot_air_balloons_CRICUT_INSTRUCTIONS.txt](hardware_gauntlet/stage4_flagship_shadowboxes/13_canyon_hot_air_balloons_CRICUT_INSTRUCTIONS.txt) · [13_canyon_hot_air_balloons_assembly_blueprint.png](hardware_gauntlet/stage4_flagship_shadowboxes/13_canyon_hot_air_balloons_assembly_blueprint.png) |
| **23** | **Aurora Cabin Contour-Relief** **NEW** | `8×8"` (`203.2 × 203.2 mm`) `contour_relief`<br>(`flagship_8x8_aurora_cabin`, `149.07 KB`, Gate 11 `True`, `0.000 mm` WASM, pre-bevel-fix `9/10` manifest) | `15L / 15M` | `23.0 min` | **VM `94.0`** (`0` err) · **BE `7.8`** | [23_aurora_cabin_contour_relief_8x8.svg](hardware_gauntlet/stage4_flagship_shadowboxes/23_aurora_cabin_contour_relief_8x8.svg) · `23_aurora_cabin_contour_relief_8x8_bundle.zip`<br>[23_aurora_cabin_contour_relief_8x8_CRICUT_INSTRUCTIONS.txt](hardware_gauntlet/stage4_flagship_shadowboxes/23_aurora_cabin_contour_relief_8x8_CRICUT_INSTRUCTIONS.txt) · [23_aurora_cabin_contour_relief_8x8_assembly_blueprint.png](hardware_gauntlet/stage4_flagship_shadowboxes/23_aurora_cabin_contour_relief_8x8_assembly_blueprint.png)<br>[23_aurora_cabin_contour_relief_8x8_preview_25d.png](hardware_gauntlet/stage4_flagship_shadowboxes/23_aurora_cabin_contour_relief_8x8_preview_25d.png) · [23_aurora_cabin_contour_relief_8x8_layer_contact_sheet.png](hardware_gauntlet/stage4_flagship_shadowboxes/23_aurora_cabin_contour_relief_8x8_layer_contact_sheet.png) |

---

## 3. Physical Measurement & Feedback Worksheet (`contracts.py` Calibration Map)

**Peel Rubric:** **A** = clean curl release, crisp edges · **B** = survives with scraper assist, slight fuzz · **C** = torn bridge, chewed apex, or lifted chad. Jot down your live numbers below so any real-world delta tunes [contracts.py](contracts.py) in one edit:

| Observation / Measurement | Pass Target | What to Record | Exact Constant(s) to Tune |
| :--- | :--- | :--- | :--- |
| **Z1 Scale & Squareness** | X `100.00 ± 0.20 mm`, Y `100.00 ± 0.25 mm`, `\|D1 - D2\| <= 0.35 mm` | X `_____` · Y `_____` · ΔD `_____` mm | `SCALE_ERR_MAX_MM`, `PT_PER_MM` / `MM_PER_PT` ([contracts.py](contracts.py#L32-L38)) |
| **Z2 Peel-Neck Ladder** (`0.8–2.0 mm`) | `1.2 mm` bridge Grade **A**; `1.0 mm` Grade **A/B** | Min Grade-A width: `_____` mm | `VM_PEEL_NECK_FAIL_MM` (`1.00`), `VM_PEEL_NECK_WARN_MM` (`1.05`) ([contracts.py](contracts.py#L70-L71)) + `min_neck_mm` ([studio_syncs.py](syncs/studio_syncs.py#L578)) |
| **Z3 Swivel Acute Darts** (`30°–90°`) | `45°–90°` crisp Grade **A**; `30°` no rip-out | Lowest clean angle: `_____°` | `VM_SWIVEL_ACUTE_FAIL_DEG` (`28.0`), `VM_SWIVEL_ACUTE_WARN_DEG` (`34.0`) ([contracts.py](contracts.py#L57-L58)) |
| **Z4 Windows & Confetti** (`2/3/4 mm`) | `0` chads dragged onto blade housing or star wheels | Smallest clean window / snags: `_____` mm / `___` | `VM_CONFETTI_FAIL_AREA_MM2` (`1.00`), `VM_CONFETTI_WARN_AREA_MM2` (`3.00`), `VM_SLIVER_FAIL_WIDTH_MM` (`0.50`) ([contracts.py](contracts.py#L66-L69)) |
| **Foam Strip Fit & Oblique Bleed** | `3.0 mm` strips & `4×4 mm` pads fit cleanly; `0` visible at 45° | Fit / bleed count at 45°: `_____` | `strip_w_mm` (`3.0`) ([assembly_guide_v2.py](vendor/py/assembly_guide_v2.py#L331)) |
| **Z5 Pinholes & Eyelet** (`Ø1.8` / `Ø3.2 mm`) | Toothpick snug (`<= 0.3 mm` stack step); eyelet pulls clean | Fit (`Snug/Tight/Loose`) · Eyelet (`P/F`) | `VM_PINHOLE_MIN_AREA_MM2` / `VM_PINHOLE_MAX_AREA_MM2` ([contracts.py](contracts.py#L73-L76)) + `hole_d_mm` (`1.8`) ([mat_frame.py](concepts/mat_frame.py#L111)) |
| **Z7 Pen Swap Drift** (`_with_pen`, opt.) | Concentric ring centered (`hypot(Δx, Δy) <= 0.50 mm`) | `(Δx, Δy) = (____, ____)` mm | `VM_PEN_EDGE_INSET_WARN_MM` (`0.50`), `JOY_XTRA_FINE_PEN_WIDTH_PT` ([contracts.py](contracts.py#L72-L91)) |
| **Actual vs. Est. Cut Time** | Within `±20%` of `CRICUT_INSTRUCTIONS.txt` | Stage 1/2/3 mins: `___ / ___ / ___` | `CUT_SPEED_MM_S` (`42.0`), `LIFT_OVERHEAD_S` (`0.35`), `MAT_SWAP_MIN` (`0.75`) ([contracts.py](contracts.py#L43-L45)) |
