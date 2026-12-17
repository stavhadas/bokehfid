# Checkpoint 2

**Status: in progress (Steps 1-2 done; Step 3 round 1 done, round 2 pending: new point boards and 8 more probe runs. The sweep waits on the points result.)**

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

## Step 3: one probe run (experiment report)

### Round 1: card_00 (grid) and points_00 (Voronoi), seed 0

#### 1. Question

Before spending about 2 GPU-hours on the sweep, run BokehNet once per scene type and check that
the whole chain works and gives sensible numbers. Specifically:

1. Does the measured blur r grow with the requested level D at all?
2. Is a map unit a **radius** (r ≈ 2D, our Phase 0 hypothesis) or a **diameter** (r ≈ D)?
3. What does D = 0 give: r ≈ 0, or the "softness floor" seen in Phase 0 (zero-map output vs
   input, PSNR 36 dB)?
4. Does BokehNet draw a uniform disc from a point of light, or another shape?
5. Does blur leak from one map region into its neighbours' measuring areas?

One run takes two minutes, so a wrong unit, convention or margin shows up here instead of after
the sweep.

#### 2. Setup

| | Texture card | Point board |
| --- | --- | --- |
| Scene | `card_00`: one plane of `bark_brown_02` filling the frame at 2 m | `points_00`: 38 emissive white spheres, 2.3–3.0 px wide in the image, on black, on a jittered 7×7 grid (≥ 120 px apart) |
| Probe map | 3×3 grid, one level per cell (`grid_level_map`) | Voronoi: each pixel gets its nearest sphere's level (`voronoi_level_map`) |
| Levels | 9 of `PROBE_LEVELS` (0–100) | 38 from `POINT_LEVELS` (0–40, 11 levels, 3–6 spheres each) |
| Measured where | Inner box of each cell: 120 px inside the cell edge, about 101 × 101 px | A 100 × 100 px window around each sphere centre |
| Ruler | `measure_effective_blur`: the disc blur of the sharp patch that best matches the output (fitted gain and offset per channel) | `measure_disc`: area of the region above 50% between background and plateau, converted to a diameter; it fails if the disc touches the window edge |

Assignment: the levels come from the scene's seed and shuffle 0 (both shuffles are drawn in one
`assign_levels` call and split), not from the run seed (see Decisions).
BokehNet: FLUX.1-dev + BokehNet LoRA, prompt "an excellent photo with a large aperture", guidance
1.0, 28 steps, tiled denoising, noise seed 0.
Cost: 111 s (board) and 116 s (card) per `run_bokeh`, 34.3 GiB peak GPU memory, as estimated in
Phase 0.

#### 3. Procedure

`python scripts/probe_once.py --scene data/scenes/calib/<scene> --seed 0 --map {grid,voronoi}`,
as one GPU job:

1. Load the scene's `aif.png`: the 8-bit sRGB image BokehNet receives.
2. Build the probe map and its measuring regions (`probe.build_probe`).
3. `run_bokeh(pipe, aif, map, seed=0, tiled=True)`.
4. Convert both the AIF and the output to linear light (`srgb_to_linear`), because blur mixes
   light linearly. Using the same 8-bit AIF the model saw keeps both sides of the comparison
   identical.
5. Measure each region (`probe.measure_probe`). A disc that fails is recorded as
   `r = empty, status = failed: <reason>`, never as a small number.
6. Save `samples.csv`, `run.json` and the figures (`src/bokehfid/probe_plots.py`) to
   `runs/phase2/once/<scene>_<map>_sh0_s0/`:
   - `sheet.png`: input, depth, map, output, overlay, and r against D on one page;
   - `overlay.png`: "requested D / measured r" printed on each region;
   - `r_vs_D.png`: measured r against D with the r = D and r = 2D lines;
   - `regions.png`: close-ups of what was measured (cards: input | output per box; boards: each
     window, brightness scaled to its own disc, measured disc outlined in yellow);
   - `error_curves.png` (cards): the ruler's error against trial diameter per cell;
   - `profiles.png` (boards): mean brightness against distance from the centre, per level.

Before the GPU run, the whole script was checked on synthetic scenes with a fake model that
draws a 2·D disc: it read back r ≈ 2·D on both kinds.

#### 4. Results

**Texture card** (`runs/phase2/once/card_00_grid_sh0_s0/`): all 9 cells measured.

| Cell | D | r (px) | r / 2D | confidence |
| --- | ---: | ---: | ---: | ---: |
| cell_11 | 0 | 2.7 | – | 0.92 |
| cell_22 | 2 | 6.5 | 1.61 | 0.97 |
| cell_00 | 4 | 6.7 | 0.84 | 0.98 |
| cell_02 | 6 | 12.1 | 1.01 | 0.97 |
| cell_12 | 8 | 16.6 | 1.04 | 0.98 |
| cell_21 | 12 | 22.9 | 0.96 | 0.94 |
| cell_20 | 20 | 36.0 | 0.90 | 0.92 |
| cell_01 | 40 | 59.0 | 0.74 | 0.79 |
| cell_10 | 65 | 115.2 | 0.89 | 0.88 |

- r rises steadily with D, and the dots follow the r = 2D line, not r = D (`r_vs_D.png`).
- Error curves (`error_curves.png`) have deep, narrow minima for D ≤ 20. At D = 40 and 65 the
  minima are wide and shallow: the 101 px output patch is nearly uniform, so many large
  diameters fit about equally well.
- In `output.png` each blurred cell ends at a sharp, straight edge where the map changes level.
  The sharp D = 0 cell in the middle stays sharp up to its border.

**Point board** (`runs/phase2/once/points_00_voronoi_sh0_s0/`): 7 of 38 spheres measured.

| Outcome | Spheres | Meaning |
| --- | ---: | --- |
| measured | 7 | all with D ≤ 4; r = 2.3–4.8 px against r_aif = 2.3–3.0 px (the sharp sphere) |
| "touches the edge of the window" | 26 | no disc; the 50% region is background structure that reaches the edge |
| "nothing above the background" | 3 | the window is empty |
| "window smaller than its disc" | 2 | the border is brighter than the centre (background structure) |

The ruler is not the cause: the sphere's light is missing from the output. If BokehNet spread
each sphere's light (the AIF window's total) over a disc of diameter 2D, the disc would stand
this far above the background (linear, median per level):

| D | 4 | 6 | 8 | 12 | 16 | 20 | 25–40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| expected disc level | 0.100 | 0.036 | 0.028 | 0.013 | 0.008 | 0.005 | ≤ 0.002 |
| brightest pixel above background, measured | 0.50 | 0.0004 | 0.0011 | 0.0003 | 0.0005 | 0.0012 | 0.001 |

From D = 6 on, the output holds 1–10% of the expected light, so the sphere is **erased**, not
blurred. At D = 6 the expected disc (0.036 linear, about 52/255 on screen) would be plainly
visible. Meanwhile BokehNet **painted** faint grey shapes onto the black background: 26.5% of
output pixels are above 10/255, against 0.03% of the input's (`output.png`, bottom left). In
`profiles.png` the curves for D ≥ 12 are flat at the background, with no step anywhere.

#### 5. Conclusions

1. **r grows with D**, and the chain (map, model, linear light, ruler) works end to end.
2. **Map units act as a radius** for texture: r / 2D = 0.96–1.04 for D = 6–12. A user who
   treats D as a diameter would get about twice the blur they ask for.
3. **D = 0 is not sharp**: it gives r ≈ 2.7 px on texture. This puts a size on the Phase 0
   softness floor. D = 2 and 4 give the same 6.5–6.7 px, so below about D = 5 BokehNet does not
   follow the map; there seems to be a smallest blur it draws. The 16 px latent tokens are a
   likely reason (Phase 2 reflection question 3).
4. **High D may fall short** of 2D (0.74–0.90 at D = 20–65), but these readings are the least
   certain (wide error-curve minima). Constant maps over larger boxes, and three seeds in the
   sweep, must confirm or reject this.
5. **No leakage** into the inner boxes: BokehNet follows the map locally and does not spread blur
   across a map edge. The 120 px margin was enough, perhaps more than needed.
6. **Disc shape on points can't be judged**: BokehNet erases 2–3 px point lights clipped at
   white and invents faint structure on black. Even a perfect, energy-conserving blur of such a
   small sphere would fall to the noise level by D ≈ 25. **The point boards as rendered can't
   measure BokehNet's response.** This is a result in itself (BokehNet doesn't turn faint small
   highlights into bokeh), but it means points can't enter the sweep yet.
   Mini-checkpoint 2a: **the sweep waits** until the points question is settled.

#### 6. Next: round 2

| Change | Why |
| --- | --- |
| New boards `board_08px_{black,grey}`, `board_16px_{black,grey}`: points_00's positions (seed 0) with 8 and 16 px spheres, on black and on dark grey (linear 0.05), AIF only (`bash jobs/render_phase1.sh boards`) | A 16 px ball carries (16/2.5)² ≈ 41× the light of a 2.5 px one, so its disc stays visible up to D = 40. Grey tests whether a non-black background stops the invented structure. A 16 px ball at D = 40 makes an ≈ 82 px disc: it still fits the window, and neighbours are ≥ 120 px away. |
| `points_00` with a constant map, D = 8 | Do the small spheres vanish even when the map has no Voronoi edges? If yes, it's the content, not the map. |
| `card_00` with constant maps, D = 40 and 65, measured on 3×3 boxes of about 261 px (`CONST_MARGIN_PX = 40`) | Tests the high-D shortfall without neighbouring cells, and larger patches give deeper error-curve minima. |
| `card_01` (a second texture) with a grid map | Are the radius convention and the 2.7 px floor the same on another material? |
| `probe_once.py --run SCENE:MAP[:LEVEL]` (repeatable) | All 8 runs in one job with one model load (about 18 min). |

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
