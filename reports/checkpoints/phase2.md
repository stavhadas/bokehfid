# Checkpoint 2

**Status: in progress (Steps 1-4 done; sweep results in `reports/experiments/phase2_sweep.md`; all Step 5 decisions made; Step 5 not started.)**

## Step 1: probe design

Hypothesis used throughout (from Phase 0/1): map units are a **CoC radius**, so a level D draws a
disc about 2·D px wide and blur reaches about D px from its source. Under the diameter hypothesis
every reach below halves, so the choices are safe either way.

Numbers from the repo:

- Texture card, 3×3 grid on 1024 px: cells of 341 px.
- Point boards (`blender/layout.py`): 38, 35 and 33 spheres (106 in all) in random cells of a 7×7
  grid, 140 px pitch, ±10 px jitter. The nearest-neighbour distance is at least 122 px (median
  133-136 px).
- `measure_disc` window: 100 px, and the disc must not touch its 2 px border.
- BokehNet sees the map in latent tokens of 16 px (VAE ×8, then 2×2 patches), so a step in the map
  is soft over about 1-2 tokens.

### Q1. Cell margin, and is a 3×3 grid enough?

**Texture grid.** A neighbouring cell at D = 100 blurs about 100 px across the border into our
cell. Add 1-2 tokens (16-32 px) because the step in the map is not sharp in latent space:

- margin ≈ 100 + 20 ≈ **120 px**. The 90 px default in the Step 2 prompt only covers neighbours up
  to about D = 70.
- inner patch = 341 − 2·120 ≈ **100 px**, larger than the 64 px patches the ruler handled in
  Phase 1 (0.1% error on texture).
- The outer cells' inner patches then start 120 px from the frame edge. That is more than the
  ruler's 100 px padding at D = 100 (diameter 200), so the reference blur uses real pixels, not
  mirrored ones.

**Is 3×3 enough?** Geometrically yes. 3×3 is also the largest grid that can carry D = 100: on
4×4 (256 px cells) a 120 px margin leaves about 16 px. Its weak point is coverage: 9 cells
cannot hold 15 levels in one run (see Q2).

**Decision: 3×3 grid, margin 120 px, all 15 levels on the cards.** The alternative was to cap
the grid at D ≤ 40 (margin about 72 px, inner patch about 200 px) and leave the high levels to the
constant maps alone. We rejected it: that leaves only 2 runs per high level, with no seed spread.

**Point boards (Voronoi).** Three limits, for a sphere with level D and a neighbour 122 px away
with level D_n:

| Limit | Condition | Max level |
| --- | --- | --- |
| Own disc fits the 100 px window | 2·D ≤ 96 | D ≤ 48 |
| Own disc stays in its Voronoi region (border ≥ 61 px away) | D ≤ 61 | D ≤ 61 |
| Neighbour's disc stays out of our window (half-width 50 px) | 122 − D_n ≥ 50 | D_n ≤ 72 |

The window is the binding limit, at D ≤ 48. The largest probe level under it is 40. Its disc is
80 px wide, which leaves 10 px of room on each side of the window, and it stays far from every
neighbour (122 − 40 = 82 px > 50 px).

**Decision: Voronoi levels capped at 40**, which is 11 levels: 0, 2, 4, 6, 8, 12, 16, 20, 25, 30,
40. The points curve stops at D = 40 and the texture curve covers 0-100. Adding D = 50 would need
a 110 px window. The geometry allows it (50 < 61, 122 − 50 = 72 > 55), but it means changing
the validated ruler setup for a single level. Not done, and no extra sparse board.

Risk for Step 3: a 2.5 px sphere spread over an 80 px disc keeps only about (2.5/80)² ≈ 0.1% of
its peak brightness per pixel, so in an 8-bit output a large disc may hardly rise above the
background. Check this in the one-run overlay.

### Q2. Samples per level

Step 5 averages over seeds first, so the fit sees **seed-averaged means**. Raw counts are those ×3.

**Points:** 3 boards × 2 shuffles × 3 seeds = 18 runs.
- raw: 106 × 2 × 3 = **636 disc measurements**
- seed-averaged: 106 × 2 = **212**, over 11 levels ≈ **19 per level** (58 raw)

**Texture, 3×3 grid:** 4 cards × 2 shuffles × 3 seeds = 24 runs.
- raw: 24 × 9 = **216 patch measurements**
- seed-averaged: 8 grids × 9 = **72**, over 15 levels ≈ **4.8 per level**: 12 levels get 5,
  3 get 4 (14-15 raw)
- Requirement for `assign_levels`: the two shuffles of one card must together cover all 15
  levels (15 + 3 repeats). Two independent shuffles could leave a level out of a card.

**Texture, constant maps:** 2 cards × 4 levels (50, 65, 80, 100) × 1 seed = 8 runs. Each gives a
grid of patches over the frame (64 px patches → up to about 250 per run). Those patches come from
one image with one seed, so they are **correlated**. They count as one sample per run, which is
**2 independent samples per high level**, with no seed spread.

**Totals:** about 850 raw region measurements (636 + 216), matching the plan's ~850. Only about
**290 independent points** go into the fit (212 + 72 + 8). The thin spot is texture: about 5
points per level on the grid, and about 7 for D ≥ 50 once the constant maps are added.

Option, not decided: a third card shuffle (+12 runs, about 22 GPU-minutes) would raise texture
to about 7 points per level.

## Step 2: probe maps and texture cards

- `src/bokehfid/maps.py`: `PROBE_LEVELS`, `POINT_LEVELS` (≤ 40), `GRID_MARGIN_PX = 120`,
  `assign_levels`, `voronoi_level_map`, `grid_level_map`, `constant_map`, `overlay_numbers`.
  Tests: `tests/test_maps.py`.
- Previews (looked at): `runs/phase2/maps_preview/voronoi_points_00.png` (38 regions, levels 0-40,
  3-4 spheres per level) and `grid_3x3.png` (inner boxes 101-102 px).
- Level assignment for the cards: all 18 cells of a card are drawn in one call
  (`assign_levels(18, rng, start=18 * card)`) and split into the two shuffles. Each card then
  covers all 15 levels, each run mixes low and high levels, and over 4 cards every level gets 4 or
  5 cells.
- Cards: `make_calib_scene.py --kind card` (one plane at 2 m, 8 px past every frame edge,
  texture `sorted(TEXTURES)[seed % 8]`, AIF + depth only, `configs: []`). Render with
  `bash jobs/render_phase1.sh cards` → `data/scenes/calib/card_00..03`. `validate_ruler.py`
  skips cards.

## Step 3: one probe run

Full report: [experiments/phase2_probe_round1.md](../experiments/phase2_probe_round1.md).
Method: [measurement_method.md](../measurement_method.md).

**Round 1** (card_00 grid, points_00 Voronoi, seed 0):
- Texture: r ≈ 2·D (within 5% for D = 6–12), so the map unit is a **radius**. D = 0 gives
  2.7 px; D = 2 and 4 both give about 6.5 px; D = 20–65 give 0.74–0.9 × 2D, with low confidence
  at D = 40 and 65. No leakage across map edges.
- Points: BokehNet erased the 2–3 px spheres for D ≥ 6 (1–10% of the expected light left) and
  invented faint shapes on the black background. Only 7 of 38 spheres were measured. The point
  boards as rendered can't measure BokehNet; the sweep waits (mini-checkpoint 2a).

**Round 2** (8 runs, seed 0). Full report:
[experiments/phase2_probe_round2.md](../experiments/phase2_probe_round2.md).
- Points: 8 and 16 px lights, on black or dark grey, either stay sharp (growth ≤ 8 px where 2D
  means 13–65 px) or vanish. Bigger lights survive more often but are not blurred. Under a
  constant D = 8 the 2.5 px lights pass through unblurred, and no structure is invented.
- On a flat grey background the map is printed as brightness: 0.05 → 0.40 linear at D = 40
  (correlation 0.93–0.95). Not on texture (brightness within ±10%).
- Texture: radius convention on both materials; brick ≈ 0.8 × 2D, bark ≈ 1.0 × 2D (one seed);
  bark constant maps: D = 40 → 74 ± 3 px (0.93 × 2D), D = 65 → 106 ± 6 px (0.81 × 2D).
- Ruler ceiling: brick at D = 80 and 100 is blurred flat and can't be measured (the 220 px
  reading is the end of the trial range, with a misleading confidence of 0.94).
- Decision-table row 3: points and texture follow different curves. Decisions for the sweep are
  listed in the report (points out of the fit, grid levels ≤ 40, flag readings at the range
  end, more constant maps).

## Step 4: revised sweep plan (after Step 3)

Step 3 showed that point boards can't give a response curve (lights stay sharp or vanish), and
that a 101 px grid cell can't measure blurs much above 100 px. The sweep is therefore texture
only:

| Part | Runs | Measured regions | Independent samples per level |
| --- | --- | --- | --- |
| Grid maps, levels 0–40 (11 levels): 4 cards × 2 shuffles × 3 seeds | 24 | 9 inner boxes (101 px) per run | 72 seed-averaged cells over 11 levels: 6 or 7 per level |
| Constant maps D = 50, 65, 80, 100: 4 cards × 4 levels × 1 seed | 16 | 9 boxes (261 px) per run, correlated within a run | 4 per level (one per card), no seed spread |
| Tiling check: constant D = 10, 30, 65 on 2 cards, tiled and untiled, seed 0 | 12 | 9 boxes per run | not used in the fit |
| **Total** | **52**, of which 2 are shared, so **50 runs** (about 2 hours: about 112 s of BokehNet and 30 s of measuring each) | | |

- The grid's 18 cells per card are drawn over the 11 levels ≤ 40 (both shuffles in one
  `assign_levels` call, as before), so each card covers every level at least once.
- A reading whose error minimum lies at the end of the ruler's trial range is recorded as
  unmeasurable (flagged, r empty) and left out of the fits.
- Point boards are not in the sweep. The points result is the Step 3 round-2 finding.
- Implemented: `probe.sweep_plan()` (the run list), `GRID_LEVELS` (0–40) and the range-end flag
  in `probe.py`; `scripts/sweep_probe.py` runs the plan (resumable: a run is done once its
  `run.json` exists) and rebuilds `runs/phase2/samples.csv` after every run; job file
  `jobs/sweep_phase2.sh`. Checked without the GPU with a fake model that draws a 2·D disc: 5 runs,
  r = 2D read back, resumed correctly.
- `samples.csv` columns: run_id, scene, kind, map_type, shuffle, level, seed, tiled, region, x,
  y, D, r, confidence, texture_energy, status.
- This replaces the Step 1 counts (Q2) and the tutorial's Step 4 table; the Notion pages get
  updated at Checkpoint 2.

## Decisions we made

- Texture grid: 3×3, `inner margin = 120 px` (the Step 2 default of 90 px changes to 120), all 15
  levels.
- Point boards: Voronoi levels ≤ 40 (11 levels), `measure_disc` window stays at 100 px, no extra
  sparse board.
- `assign_levels`: coverage balanced across the shuffles of one scene, not per run.
- Level shuffles are seeded by the scene and a shuffle number (0 or 1), not by the run seed
  (Step 3 prompt changed). The three seeds of one shuffle repeat the same map, so their spread
  is BokehNet's own randomness and Step 5 can average them per region. For boards and cards
  alike, both shuffles are drawn in one `assign_levels` call and split.
- Step 3 round 1: the 2.5 px point boards can't measure BokehNet (it erases the points). Round 2
  tries 8 and 16 px balls on black and dark grey, rendered in Blender at points_00's positions.
- Constant maps on cards are measured on 3×3 boxes with a 40 px margin (about 261 px); grid maps
  keep the 120 px margin.
- After Step 3 round 2: **point boards are not used for the response curve.** BokehNet does not
  blur point lights into discs (they stay sharp or vanish at every size tried), so there is no
  disc size to fit. This is reported as a finding on its own. The response curve, and Correction
  A, come from texture only. Consequence: a correction that only changes the map can't fix point
  lights either.
- Grid maps use levels ≤ 40; levels 50–100 are measured with constant maps on 261 px boxes, on
  all 4 cards.
- Readings with the error minimum at the end of the trial range are flagged as unmeasurable
  and excluded from fits.
- After the sweep (`reports/experiments/phase2_sweep.md`), for Step 5:
  - **Thresholds:** try several confidence and texture-energy thresholds and compare their
    effect on the curve and on how many readings remain, then choose.
  - **Dead zone (D < 8):** fit all three options and compare: (a) only D >= 8; (b) through every
    D; (c) P(blurred | D) and the size of the blur when blurred.
  - **One response curve for all textures**, not one per card. The card spread stays as
    leftover error.
  - **Grid and constant maps are pooled as they are**, in one fit. The step of about 8% at
    D = 40–50, which comes from the change of map type (constant maps give more blur at the
    same D), is stated in the report as a known limit of the curve above D = 50.
  - **Keep tiled denoising** for the curve, both corrections and the final evaluation. The
    curve holds for tiled runs only, and the report says so. Untiled gives 1.3-1.5x more blur at
    D = 30-65; this is reported as a side finding from the 12 tiling-check runs (no new runs).
