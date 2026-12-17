# Experiment: the Phase 2 response sweep

Phase 2, Step 4 · run 2026-12-17 · 50 BokehNet runs, 450 readings · data in
`runs/phase2/samples.csv`, one folder per run in `runs/phase2/sweep/` · figures made by
`scripts/reports/phase2_sweep_figures.py`.

## Summary

- **Most of the range follows one curve.** From D = 8 to D = 50, BokehNet draws a blur of
  about 0.85–0.95 × 2D on every texture. The radius convention from the probe rounds holds.
- **Above D = 50 the blur falls behind the request.** By D = 100 it reaches only about 0.77 × 2D
  (about 150 px instead of 200 px). The cards differ by up to 26 px there.
- **Below D = 8 there is a dead zone.** A cell asking for D = 2–6 is either blurred to roughly
  2D or left sharp (about 2 px). Which of the two happens doesn't depend on the seed, and doesn't
  depend on the cell's own D or texture either: the same cell flips when only the rest of the
  map changes. With D = 10 everywhere, the whole image stays nearly sharp (r ≈ 5 px).
- **Tiling shrinks the blur.** With tiled denoising (the upstream default, and our convention),
  the blur at D = 30–65 is 1.3–1.5 times smaller than without it.
- **Denim is hard to measure.** Its confidence is low, it holds 9 of the 12 unmeasured readings,
  and its grid D = 40 readings scatter from 52 to 206 px.
- **Seed noise is small:** a typical spread across seeds is 0.65 px, about 4% of r. The
  differences above are real effects, not noise.

## 1. What the sweep was for

The probe rounds (reports `phase2_probe_round1.md` and `round2.md`) showed one card at a time
that r ≈ 2D for textures, and that point lights can't be measured. The sweep repeats the
texture measurement over enough cases to draw the **response curve** r(D) that Correction A
will invert, and to check four things:

1. Does the curve hold across textures (four cards), or does it change with content?
2. How much does it move between seeds?
3. Is a cell's blur set by its own D only, or also by the rest of the map? We compare two
   level shuffles per card, and grid maps against constant maps.
4. Does tiled denoising change the blur?

## 2. Setup

| Part | Scenes | Map | Levels (D) | Seeds | Runs |
|---|---|---|---|---|---|
| Grid | card_00–03: bark, brick, cobblestone, denim | 3×3 cells, measured in a 101 px box at each cell's centre | 0, 2, 4, 6, 8, 12, 16, 20, 25, 30, 40 | 0, 1, 2 | 4 cards × 2 shuffles × 3 seeds = 24 |
| Constant | card_00–03 | the same D everywhere, measured in nine 261 px boxes | 50, 65, 80, 100 | 0 | 16 |
| Tiling | card_00, card_01 | constant | 10, 30, 65 | 0 | 12, of which 10 are new (tiled D = 65 is shared with the constant part) |

- **Fixed settings:** BokehNet at 28 steps, guidance 1.0, 1024 px. Denoising was tiled except in
  the untiled half of the tiling check.
- **Ruler:** the box ruler in linear light, as described in `reports/measurement_method.md`. It
  returns r, the disc diameter that best explains the output, and a confidence (how deep the
  error minimum is). A reading whose minimum falls at the end of the ruler's range (220 px) is
  stored as *unmeasured*.
- **Time:** about 131 s per tiled run and 76 s per untiled run. The whole sweep took 103 min on
  the A100.

## 3. Results

### 3.1 The response curve

![measured r against D](../figures/phase2_sweep/r_vs_D.png)

- **Axes:** each dot is one grid cell (the mean of its 3 seeds); squares are constant maps
  (mean ± sd of the 9 boxes). The dotted line is r = 2D, the dashed line r = D.
- **Hollow dots:** readings with confidence below 0.7. That cut-off is only for drawing; the
  threshold for the fit is a decision for Step 5.

| D | cells or boxes | median r (px) | median r / 2D | note |
|---|---|---|---|---|
| 0 | 7 cells | 2.2 | – | the sharp floor (1.6–3.4 px) |
| 2 | 7 | 3.0 | 0.75 | dead zone: 3 of 7 cells blurred |
| 4 | 7 | 2.2 | 0.28 | dead zone: 2 of 7 blurred |
| 6 | 7 | 5.9 | 0.49 | dead zone: 4 of 7 blurred |
| 8 | 7 | 14.2 | 0.89 | 7 of 7 blurred (denim's one cell at 4 px) |
| 12 | 7 | 23.3 | 0.97 | |
| 16 | 6 | 27.6 | 0.86 | |
| 20 | 6 | 34.4 | 0.86 | |
| 25 | 6 | 43.6 | 0.87 | |
| 30 | 6 | 52.5 | 0.87 | constant map at D = 30: 0.94 |
| 40 | 6 | 68.3 | 0.85 | two of these are denim, with confidence 0.3–0.44 |
| 50 | 35 boxes | 95 | 0.95 | card means 87–104 |
| 65 | 35 | 114 | 0.88 | card means 106–122 |
| 80 | 34 | 128 | 0.80 | card means 123–136 |
| 100 | 29 | 153 | 0.77 | card means 138–164 |

- **D = 8 to 50:** the curve is nearly a straight line, r ≈ 0.85–0.95 × 2D.
- **Above 50:** it bends down. Each extra unit of D adds less blur: about 1.1 px per unit from
  65 to 100, against the 2 px that 2D would add.
- **Grid against constant:** at the same D, constant maps give slightly more blur than grid
  cells. At D = 30 the ratio is 0.94 for constant and 0.87 for grid. This is the first hint that
  the map around a cell matters (see 3.2).

### 3.2 Low D: blurred or left sharp, depending on the rest of the map

![low D cells](../figures/phase2_sweep/low_D_cells.png)

- **The pattern:** below D = 8 the readings don't scatter around a curve. They fall into two
  groups: about 2D, or the sharp floor.
- **Not seed noise:** the 3 seeds of one cell agree (the bars are short).
- **Not the texture:** all four cards show both groups.
- **Not the cell itself:** in this pair, the same box of bark asks for D = 4 in both runs. Only
  the other eight cells differ.

![the same cell under two maps](../figures/phase2_sweep/low_D_context.png)

- **Shuffle 0:** the top-left cell is blurred to 7.3 px.
- **Shuffle 1:** the same cell stays sharp (1.9 px), and so does the whole top row (D = 4, 6, 0).
- **No simple neighbour rule:** we looked for one, such as "blurred when next to a large D",
  and found counter-examples on other cards. The deciding factor is some property of the map as
  a whole that we haven't identified.

**Constant D = 10 makes it plain.** With D = 10 everywhere, bark and brick come out at about 5 px
(0.26 × 2D), and many boxes are fully sharp:

![constant D = 10, tiled and untiled](../figures/phase2_sweep/const10_tiling.png)

The left image, tiled, is the brick texture almost unchanged (r ≈ 2). The right image, untiled,
is blurred to about 12 px.

What this suggests: BokehNet seems to treat a small D as "this is the in-focus part", unless
something in the map tells it otherwise. That matches its training, where every map has an
in-focus region. In practice the response at D < 8 is **not a function of D alone**.

### 3.3 Tiling

![tiled against untiled](../figures/phase2_sweep/tiling.png)

| D (constant) | bark, tiled | bark, untiled | brick, tiled | brick, untiled |
|---|---|---|---|---|
| 10 | 5.0 | 6.5 | 5.5 | 12.4 |
| 30 | 56.8 | 74.0 | 56.5 | 73.1 |
| 65 | 105.6 | 162.6 | 108.4 | 157.9 |

- **Size of the effect:** untiled denoising gives 1.3 times the blur at D = 30 and 1.5 times at
  D = 65. Untiled, the ratio r / 2D is about 1.2 at both levels. Tiled, it is 0.94 and 0.82.
- **How tiling works:** BokehNet works on 512 px tiles (32 latent pixels, 9 tiles with 12.5%
  overlap) and blends them. A tile sees only part of the image, which seems to cap how large a
  blur it draws.
- **Cost:** untiled is twice as fast (53 s against 113 s).
- **Artifacts:** upstream warns that it may cause "severe artifacts" at about 1000 px. We saw
  none in these six runs, but they are all flat cards.
- **This is a large effect:** a correction fitted on tiled output would be wrong by 30–50% if
  someone ran BokehNet untiled.

### 3.4 Content, seeds and the ruler's limits

- **Seeds:** within a grid cell, the sd over 3 seeds has a median of 0.65 px, with 90% of
  cells under 2.9 px. Relative to r, that's a median of 3.5–5% per card.
- **Cards:** at D = 50–100 the four cards' means differ by 12–26 px. That's far more than seed
  noise, so texture has a real, if modest, effect at high D. There's no fixed order between the
  cards: cobblestone and denim are highest at 50–65, brick and cobblestone at 100.
- **Denim (card_03)** has the lowest confidence everywhere:
  - 0.5–0.6 at D = 2;
  - 0.3–0.44 at grid D = 40;
  - 0.2 at constant D = 100.

  Its fine, regular weave turns into flat colour quickly, and a repeating pattern can fit
  several blur sizes almost equally well. Its grid D = 40 readings (52, 55, 64, 92, 98 and 206 px)
  can't be trusted. They are the two hollow dots near D = 41 in the first figure.
- **Unmeasured readings (12 of 450):**
  - 7 are denim at D = 50–100;
  - 3 are cobblestone at D = 100;
  - 1 is bark at D = 100;
  - 1 is bark at untiled D = 65.

  All are cases where the box is blurred flat. They mark where the ruler stops working, not
  where BokehNet fails.

## 4. Conclusions

1. **For D ≥ 8 there is a usable response curve.** It is close to linear up to about D = 50
   (r ≈ 0.9 × 2D) and flattens above that, to 0.77 × 2D at D = 100. Correction A can invert this
   part.
2. **The radius convention holds:** `NAIVE_UNITS` = radius. The map's value is close to half the
   blur diameter it produces, never close to the whole diameter.
3. **Below D ≈ 8 there is a dead zone**, set by the map as a whole and not by D. No
   inverse curve can fix it: the same D gives either about 2D or no blur. Small requested blurs
   will stay unreliable after Correction A. This is a candidate job for Correction B, which can
   see the whole map.
4. **Content matters, but less than the map and tiling do.** The cards differ by up to 26 px
   at the top of the range, and the seeds by only about 1 px.
5. **Tiling is part of the model's response.** The curve we measured is valid for tiled
   denoising only, our convention and the upstream default at 1024 px.

## 5. Decisions for Step 5 (the fit)

| # | Question | Decision |
|---|---|---|
| 1 | Which readings go into the fit (confidence and texture-energy thresholds) | **Try several thresholds and compare** what each does to the curve and to how many readings remain. Choose after the comparison. |
| 2 | The dead zone (D < 8) | **Fit all three options and compare:** (a) only D ≥ 8; (b) through every D; (c) the probability of blurring plus the size of the blur. |
| 3 | Grid and constant maps, pooled or apart | **Pool them as they are** (option 1 in 5.1). The fit uses grid cells and constant-map boxes together. The report states the step of about 8% at D = 40–50, which comes from the change of map type. |
| 4 | One curve for all textures, or one per card | **One curve for all textures.** At test time Correction A doesn't know the texture, so the spread between cards stays as leftover error. |
| 5 | Tiled or untiled | **Keep tiled** (the convention and the upstream default). The curve, both corrections and the final evaluation use tiled denoising, and the report says the curve holds for tiled only. The untiled result from the 12 tiling-check runs is reported as a side finding, with no extra GPU time. |

### 5.1 Grid maps against constant maps

**The issue.** The two map types give different blur for the same D, and they cover different
parts of the range. That means the curve's lower part and upper part come from two different
experiments.

- **Grid map.** The image is split into 9 cells, and each cell asks for its own D. BokehNet sees
  sharp and blurred areas side by side, as in a real photo, where the map changes with depth.
  We use it for D = 0–40.
- **Constant map.** The whole image asks for the same D. It's a cleaner measurement, with no
  neighbours and larger boxes, but no real scene looks like that. We use it for D = 50–100,
  because a 101 px grid box can't measure blurs above about 100 px.

![the two map types](../figures/phase2_sweep/map_types.png)

**Example 1: the same D, two map types.** Bark (card_00) asks for D = 30:

| Map | Measured r | r / 2D |
|---|---|---|
| Constant: all 9 boxes at D = 30 | 56.8 px (range 52.6–60.3) | 0.95 |
| Grid: one cell at D = 30, its neighbours at other levels | 52.2 px | 0.87 |

Brick (card_01) shows the same thing: constant 56.5 px against grid cells at 50.9 and 46.4 px.

**Example 2: grid D = 40 is about as blurred as constant D = 30.** On bark, the grid cell at
D = 40 measures 58.8 px, about the same as constant D = 30 (56.8 px). If we pool the two types
naively, the curve rises slowly up to 40 (grid points) and then jumps up at 50 (constant
points, ratio 0.95). Part of that jump is the change of map type, not BokehNet's response to D.

**Why it matters for Correction A.** At test time the map comes from a real depth map, so it
always has different values side by side. In that respect it's closer to a grid than to a
constant map. A curve whose upper part comes from constant maps may therefore overestimate the
blur BokehNet draws at D ≥ 50 in a real scene by about 8%. Correction A would then ask for too
little.

**The options**, drawn on the sweep data below. Only grid cells at D >= 8 are shown, since the dead
zone is a separate question. Each line joins the median per D, to show the idea; it is not the
fit.

![four ways to combine grid and constant maps](../figures/phase2_sweep/grid_vs_const_options.png)

- **Pool them as they are (chosen).** This is the simplest. We accept a step of about 8% near D = 40–50
  and say so in the report.
- **Scale the constant points down** by the grid / constant ratio at D = 30. That ratio is
  0.87 / 0.95, about 0.92, measured on bark and brick only. The curve is smoother, but the
  correction rests on one level and two cards.
- **Keep them as two curves** and report the gap. Correction A uses the grid curve up to 40,
  and the constant curve above that, with a warning.
- **Measure the overlap (more GPU time).** For example, constant maps at D = 20 and 40 on all four
  cards: 8 runs, about 18 min. This would show whether the gap is a fixed 8% or changes with D.
  Today the only level with both map types is D = 30, on two cards (panel 4: the orange squares
  at 30). The green bars show where the new points could land: at the grid curve (no gap) or
  about 8% above it.

### 5.2 Tiled against untiled denoising

**What tiling is.** BokehNet does not denoise the 1024 px image in one piece:

- **The tiles:** the latent (64 × 64) is cut into 9 overlapping tiles of 32 × 32, which is 512 px
  each. Tiles start at 0, 448 and 512 px in each direction, so neighbouring
  tiles overlap by at least 64 px.
- **Denoising:** at every step each tile is denoised on its own, with its own crop of the image
  and the map. The tiles are then blended back together.
- **Who uses it:** upstream switches tiling on by default for images of 512 px and up. Its demo
  warns that switching it off at about 1000 px "may cause severe artifacts". We use tiled
  everywhere (CLAUDE.md), except in this check.

**Example 1: the size of the effect** (constant maps, seed 0, the range over the 9 boxes):

| D | Bark, tiled | Bark, untiled | Brick, tiled | Brick, untiled |
|---|---|---|---|---|
| 30 | 56.8 (52.6–60.3) | 74.0 (71.7–77.1) | 56.5 (53.0–59.3) | 73.1 (70.9–75.7) |
| 65 | 105.6 (96.3–118.8) | 162.6 (148.3–171.3) | 108.4 (98.3–115.4) | 157.9 (143.4–172.6) |

A request for D = 65 means a 130 px blur under the radius convention. Tiled, it gives about
106 px (too little); untiled, about 160 px (too much). Neither mode is "correct": each needs its
own curve.

**Example 2: tiling makes the dead zone patchy.** At D = 10 everywhere:
- **Untiled:** all 9 brick boxes come out the same, at 12.0–12.9 px.
- **Tiled:** the boxes range from 2.0 px (sharp) to 9.7 px (blurred).

Since the 9 boxes sit in different tiles, each tile seems to decide on its own whether to blur.
See `const10_tiling.png`.

**Example 3: why this matters for the project.** Suppose we fit Correction A on tiled output,
and a user runs BokehNet untiled. To get a 100 px blur, Correction A asks for about D = 60
(since tiled, r ≈ 0.85 × 2D). Untiled, that request gives about 145 px, 45% too much. The
correction belongs to one mode only.

**The options:**
- **Keep tiled (the current convention; chosen).** It's the upstream default at our resolution, and what
  a user of Genfocus gets. The curve, both corrections and the final evaluation all use tiled,
  and the report says so.
- **Switch to untiled.** It's 2× faster (53 s against 113 s), and its blur is closer to
  proportional to D (r / 2D ≈ 1.2 at both D = 30 and 65). But it's not the default, upstream warns
  of artifacts, and the sweep would have to be run again (about 1 hour).
- **Keep tiled, and report untiled as a side result.** This is the first option plus a short
  section on how much the mode matters, using the 12 runs we already have. No extra GPU time.
