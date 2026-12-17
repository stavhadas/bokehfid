# Checkpoint 2

**Status: Steps 1-6 done; Checkpoint 2 run on 2026-12-17. Sweep report: `reports/experiments/phase2_sweep.md`.**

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

## Step 5: the response curve

Code: `src/bokehfid/response.py` (fits), `scripts/analyze_response.py` (run it from the repo
root). Figure: [figures/phase2_response.png](../figures/phase2_response.png). Curves:
`reports/response/response_texture_{a,b,c}.json` (also in `runs/phase2/`). Every threshold pair:
[response/threshold_comparison.csv](../response/threshold_comparison.csv). Readings:
`reports/phase2_samples.csv` (a copy of `runs/phase2/samples.csv`).

**What goes into the fit.**
- Tiled runs on the 4 texture cards, with grid and constant maps pooled.
- The tiling check's constant D = 10 and 30 runs are left out, as the Step 4 table says; its
  tiled D = 65 runs are the constant-map runs themselves.
- Readings must have confidence ≥ 0.7 (approved), with no texture-energy filter (approved).
  That keeps 287 of 349 measured readings.
- Seeds are averaged per region, giving 160 cells: 66 grid cells (3 seeds each) and 94
  constant-map boxes (one seed per map, so no seed spread).
- Each cell is weighted by its number of seeds.

**Fits** (confidence ≥ 0.7, no energy filter):

| kind | dead-zone option | cells | a | b (px) | s (px) | R² | median seed std |
| --- | --- | --- | --- | --- | --- | --- | --- |
| texture | a: only D ≥ 8 | 135 | 1.667 | 2.06 | 165.5 | 0.964 | 0.63 px |
| texture | b: every D as it is | 160 | 1.698 | 0.30 | 165.5 | 0.975 | 0.63 px |
| texture | c: blurred cells + P(blurred \| D) | 144 | 1.675 | 1.57 | 165.5 | 0.970 | 0.63 px |

- **s = 165.5 px is the fitted line's value at D = 100, the end of the data.** The fit
  found no level where the curve flattens, so s is not a measured saturation.
- **The isotonic curve (option b)**, in px:

| D | 0 | 2 | 4 | 6 | 8 | 12 | 16 | 20 | 25 | 30 | 40 | 50 | 65 | 80 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r | 2.2 | 3.7 | 3.7 | 6.8 | 13.2 | 21.8 | 27.0 | 34.7 | 44.7 | 51.7 | 65.8 | 92.7 | 111.8 | 129.8 | 165.5 |
| r / 2D | – | 0.92 | 0.46 | 0.57 | 0.82 | 0.91 | 0.84 | 0.87 | 0.89 | 0.86 | 0.82 | 0.93 | 0.86 | 0.81 | 0.83 |

- **The three options differ only below D = 8.** At D = 4:
  - option b gives 3.7 px (the average of sharp and blurred cells);
  - option c gives 7.2 px (the blurred cells only);
  - option a makes no claim.
  
  From D = 8 up the three isotonic curves are identical.
- **Option c's logistic** is P(blurred | D) = 1 / (1 + e^-(−2.39 + 0.556·D)). It gives 50% at
  D ≈ 4.3 and 95% at D ≈ 9.6.
- **Thresholds hardly move the curve.**
  - Over confidence 0–0.8 (no energy filter), the isotonic r at D = 30 stays at 51.7–52.4 px and
    at D = 65 at 111.8–114.7 px. The slope a stays at 1.66–1.71.
  - Without the confidence cut, R² drops to 0.91–0.94 (denim's unsure readings). The cut
    mainly removes noise, not signal.
  - An energy cut of 0.0005 removes almost all of brick and raises a to 1.83–1.90, with s near
    135. That fits brick being the card with the least blur, not brick being unreadable,
    which supports leaving the energy filter off.
- **Tiling check** (mean r over seed 0's boxes, px; the ratio is untiled / tiled):

| card | D = 10 | D = 30 | D = 65 |
| --- | --- | --- | --- |
| bark | 5.0 → 6.5 (1.31) | 56.8 → 74.0 (1.30) | 105.6 → 162.6 (1.54) |
| brick | 5.5 → 12.4 (2.26) | 56.5 → 73.1 (1.29) | 108.4 → 157.9 (1.46) |

## Step 6: what kind of instrument is BokehNet? (texture, tiled)

These answers were drafted by Claude at the students' request, from the Step 5 numbers.

1. **Convention: radius.**
   - BokehMe, the renderer behind Genfocus's training data, uses the map value as a disc
     radius in pixels (`phase0.md`, item 7).
   - A user following the paper therefore asks for D = r_star / 2. So **`NAIVE_UNITS =
     "radius"`** (in `maps.py`), and the uncorrected baseline is `D_naive = r_star / 2`.
   - The data agree: r is closer to 2D than to D at every D ≥ 8.
2. **Gain and offset against the naive line r = 2D: BokehNet under-blurs by about 15%.**
   - The gain is a ≈ 1.70 against 2.0 (0.85). The offset is small (b = 0.3 px with option b,
     2 px with a).
   - In pixels, the shortfall is 2–5 px for D = 8–25, 8 px at D = 30, and 14 px at D = 40
     (grid).
   - On constant maps it is 7 px at D = 50, 18 px at 65, 30 px at 80 and 35 px at 100.
   - r / 2D falls from about 0.9 (D = 12–30) to about 0.82 (D = 80–100).
   - **The dead zone:** below D ≈ 8 a cell is left sharp about half the time (50% at D ≈ 4.3),
     so the average rendered blur there is only 0.46–0.57 × 2D. Changing the requested value
     can't fix this reliably: whether a cell blurs depends on the rest of the map.
3. **Saturation: none up to D = 100.**
   - The isotonic curve keeps rising (129.8 → 165.5 px from D = 80 to 100). The parametric s
     falls at the end of the data.
   - Above D = 100 the code clips the map (Phase 0). That is the code's clip, not the model
     saturating.
   - The top of the range is the least sure part of the curve:
     - only 12 constant boxes pass at D = 100 (5 readings are unmeasured, at the ruler's
       220 px ceiling);
     - the card means spread by 17.5 px there.
4. **Content.**
   - **Points of light don't follow any curve.** BokehNet leaves them sharp or erases them
     (Step 3). No D value makes a disc, so a correction that only changes the map can't
     fix points.
   - **The four textures follow one curve,** with an offset per card. The mean residual
     against the isotonic curve (D ≥ 8) is:
     - cobblestone +5.1 px;
     - brick −0.7 px;
     - denim −1.4 px;
     - bark −5.4 px.
     
     The spread between cards at one D is 4–8 px up to D = 30, and 15–18 px at D ≥ 40.
5. **Noise against systematic error.**
   - **Seed noise is small:** median seed std 0.63 px. It grows with D, from about 0.4 px at
     D ≤ 12 to about 2–3 px at D = 30–40, which is 3–4% of r.
   - **The systematic shortfall is 3–12× larger:**
     - 5 px against 0.4–1.7 px at D = 16–25;
     - 14 px against 2.9 px at D = 40.
     
     So Correction A can remove most of the error.
   - **What A cannot remove:**
     - the seed noise;
     - the spread between cards (residual sd around the curve: 4.2 px on grid cells, 11.3 px
       on constant boxes);
     - the dead zone.
     
     That leftover is what Correction B (content-aware) could still target.

**Decision-table row: row 2, "a systematic gain/offset", for texture.**
- r is 0.82–0.93 × the naive 2D at every D ≥ 8, with a shape that rises without saturating.
  The systematic error (5–35 px) is far larger than the seed noise, so an inverse curve
  (Correction A) should remove most of it.
- Row 3 holds in a weaker form: content does matter, but points have no curve at all. The
  card-to-card offsets (±5 px) and the dead zone are what Phase 4 tests whether
  content-awareness can fix.
- Points are reported as a limit of map-only corrections, not given a second curve.

## Checkpoint 2

```txt
RESULTS
- runs done: 50 (40 sweep + 12 tiling check, 2 shared); samples kept: points 0 (not measurable,
  Step 3), texture 287 readings -> 160 seed-averaged cells (confidence >= 0.7, no energy filter)
- fits (kind: a, b, s, R^2, median seed std), texture only:
    texture, option a (D >= 8):      1.667, 2.06, 165.5, 0.964, 0.63 px
    texture, option b (all D):       1.698, 0.30, 165.5, 0.975, 0.63 px
    texture, option c (blurred only + logistic, 50% at D = 4.3): 1.675, 1.57, 165.5, 0.970, 0.63 px
    points: none (BokehNet does not blur point lights into discs); all = texture
- convention: radius; NAIVE_UNITS = "radius" (D_naive = r_star / 2)
- decision-table row: 2 (systematic gain/offset, texture). BokehNet under-blurs by ~15%
  (r = 0.82-0.93 x 2D for D >= 8), with no saturation up to D = 100, and the error (5-35 px)
  is 3-12x the seed noise. Content matters in two places that A can't fix: points stay sharp,
  and cards sit +-5 px around the curve.
- disc shape observations: points are not blurred into discs (sharp or erased); texture blur is
  disc-like enough that the box ruler fits it with confidence 0.8-0.99 (except denim)
- tiling check: r tiled vs untiled (bark / brick): D = 10: 5.0/6.5, 5.5/12.4;
  D = 30: 56.8/74.0, 56.5/73.1; D = 65: 105.6/162.6, 108.4/157.9 (untiled 1.3-1.5x)
FIGURES   reports/figures/phase2_response.png, reports/figures/phase2_probe_round1/card_sheet.png
SURPRISES / OPEN QUESTIONS
- dead zone below D = 8: cells blur or stay sharp depending on the rest of the map
- constant maps give ~8% more blur than grid cells at the same D (pooled; a step at D = 40-50)
- which dead-zone option Correction A inverts (a, b or c) is open, for Phase 3
- the top of the curve (D = 80-100) rests on few constant boxes with a wide spread between cards
```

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
- Step 5 thresholds: **confidence >= 0.7, no texture-energy filter** (approved before the fit).
  The comparison table shows the curve hardly depends on them.
- The tiling check's constant D = 10 and 30 runs are not in the fit (as planned in Step 4).
- `NAIVE_UNITS = "radius"`: the uncorrected baseline asks for D = r_star / 2 (from BokehMe's
  definition, not from the fit).
- Decision-table row 2 (systematic gain/offset, texture). Points are reported as a limit of
  map-only corrections.
- Open for Phase 3: which dead-zone option (a, b or c) Correction A inverts.
