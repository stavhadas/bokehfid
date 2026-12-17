# Checkpoint 2

**Status: in progress (Steps 1-2 done, cards rendered; Step 3 code done, the two probe runs still to run on the cluster).**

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

- `src/bokehfid/probe.py`: `build_probe(meta, map_type, shuffle, level)` gives the map and its
  regions (sphere centres on boards, the 9 inner boxes on cards, for constant maps too), and
  `measure_probe(aif_lin, out_lin, probe)` gives one row per region:
  `region, x, y, D, r, r_aif, confidence, texture_energy, status`. A disc that does not fit the
  100 px window, or that is not found, gets an empty `r` and `status = failed: ...`. `r_aif` is
  the sphere's own size on the sharp image, so `r` at D = 0 can be read against it.
- `scripts/probe_once.py --scene ... --seed 0 --map {voronoi,grid,const} [--level L] [--shuffle 0]`
  writes `runs/phase2/once/<scene>_<map>_sh<shuffle>_s<seed>/`:
  - `sheet.png`: overview of input, depth, map, output, overlay and r against D;
  - `input.png`, `depth.png` (not used in probe mode, shown for context), `map.png`,
    `output.png`, `overlay.png` ("D / r" per region);
  - `r_vs_D.png`: measured r against D with the r = D and r = 2D lines (failed discs as crosses);
  - `regions.png`: boards: every 100 px measuring window with the 50% contour (the measured
    disc); cards: input | output of each inner box;
  - `profiles.png` (boards): mean radial profile per level, to tell a uniform disc (flat, then
    a sharp drop at r/2) from a soft blob;
  - `error_curves.png` (cards): the ruler's error curve for each cell, with its minimum, D and 2D;
  - `samples.csv`, `run.json`. Figure code is in `src/bokehfid/probe_plots.py`.
- Both the AIF and the output are measured from 8-bit PNGs via `srgb_to_linear`: the AIF is the
  same image BokehNet got.
- Checked without the GPU on synthetic scenes with a fake model that draws a 2·D disc: the
  script reads back r ≈ 2·D on both kinds.

### Answers (after the two runs)

- At D = 0: …
- Three levels, r vs D: …
- Disc shape: …
- Leakage across cell borders: …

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
