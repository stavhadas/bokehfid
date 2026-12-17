# Experiment: why points fail, and how far texture can be trusted

*Phase 2, Step 3, round 2. Eight runs, all with random seed 0.*
*Round 1: [phase2_probe_round1.md](phase2_probe_round1.md). Method:
[measurement_method.md](../measurement_method.md).*

## Summary

Round 1 found that BokehNet follows its map on texture (r ≈ 2D, a radius) but erases small
points of light. Round 2 tested whether bigger, brighter points fare better, and checked the
texture result at large blur and on a second material.

- **BokehNet does not turn points of light into bokeh discs, at any size we tried.** Lights 2.5,
  8 and 16 px wide either **stay sharp** (they grow by 0–8 px where a real lens would add 13–65
  px) or **disappear**. Larger lights survive more often, but they are not blurred.
- **On a flat background the map is printed into the image as brightness.** On dark grey, a
  region asked for D = 40 comes out eight times brighter than the input (0.40 against 0.05
  linear), and the region boundaries of the map become visible as tiles.
- **On texture the radius convention holds, but the gain varies.** Bark gives r ≈ 1.0 × 2D for
  small and medium requests; brick gives about 0.8 × 2D. At large requests both fall short: on
  bark, D = 40 gives 0.93 × 2D and D = 65 gives 0.81 × 2D (constant maps, large patches).
- **The ruler has a ceiling.** When a measuring patch is blurred until it is flat (brick at
  D = 80 and 100), there is nothing left to measure. The ruler then returns a meaningless number
  with high confidence, so the sweep must recognise this case and treat it separately.

For the project this is the decision table's third row: **points and texture follow different
curves; content matters.**

## 1. Questions for this round

| # | Question | Test |
| --- | --- | --- |
| 1 | Were the round-1 points erased because they were too small and faint? | The same layout with **8 and 16 px** lights (10× and 41× more light) |
| 2 | Does the black background cause the invented shapes? | The same boards on **dark grey** (linear 0.05) |
| 3 | Were the points erased because of the map's region boundaries? | The round-1 board with the **same request everywhere** (D = 8) |
| 4 | Is the shortfall at large D real, or a small-patch artefact? | Bark with a constant D = 40 and 65, measured on patches 2.6× wider (261 px) |
| 5 | Does a different texture give the same numbers? | **Brick** with a 3 × 3 grid map |

The new boards were rendered in Blender at exactly the round-1 positions, so only size and
background changed. Each run took 111–119 s; all eight ran in one job.

## 2. Points of light

### Bigger lights survive more often, but are not blurred

![Growth and survival](../figures/phase2_probe_round2/points_growth_survival.png)

*Left: how much each surviving light grew beyond its own size, against the request. The dotted
line is what a lens would do (r = 2D). Right: the share of lights still found, per requested
level.*

| Requested D | 0–4 | 6 | 8 | 12 | 16 | 20 | 25 | 30 | 40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Found: 2.5 px or 8 px on black | 7/8 | 0/3 | 0/2 | 0/5 | 0/6 | 0/2 | 0/5 | 0/5 | 0/2 |
| Found: 16 px on black | 8/8 | 1/3 | 2/2 | 4/5 | 2/6 | 0/2 | 2/5 | 1/5 | 0/2 |
| Growth of the 16 px lights found (px) | 0 | 0 | +4 | +2 | +4 | – | +5 | +8 | – |
| Expected growth if r = 2D (px) | 0–2 | +4 | +7 | +13 | +20 | +27 | +36 | +46 | +65 |

Three things stand out:

- **Nothing is blurred as requested.** The largest growth measured anywhere is 8 px, where a lens
  would add 46 px. The lights that survive keep a sharp core with at most a soft halo.
- **Size helps survival, not blurring.** 16 px lights survive at D = 8–30 where the small ones all
  vanished, but they still barely grow.
- **Where a light is lost, the request is high.** Lights vanish mostly in the regions with the
  largest requests (the left side of the image below), and survive in low-request regions.

![16 px board on black](../figures/phase2_probe_round2/board_16px_black_sheet.png)

*16 px lights on black. In the output (bottom left), the lights in the high-request regions on
the left are gone, and a faint shape appears at the bottom left.*

![Close-ups](../figures/phase2_probe_round2/board_16px_black_regions.png)

*Each light's measuring window, sorted by request, brightness scaled to each window's own
range. Survivors keep a sharp disc the size of the original light. Failed windows show only
stretched background.*

### With the same request everywhere, the small lights stay sharp

![Constant D = 8 on the round-1 board](../figures/phase2_probe_round2/points_00_const8_sheet.png)

With D = 8 everywhere, 29 of the 38 small lights are still there, measured at 2.3 px against
their own 2.8 px: **not blurred at all**, where a lens would make them about 16 px wide. The
output is also clean: 0.04% of its pixels are above 10/255, against 26.5% when the same board had
a Voronoi map. So the map's variation, not the lights, is what makes BokehNet invent structure
on black. Under a uniform request the lights simply pass through unblurred.

### On a flat background the map becomes brightness

![16 px board on grey](../figures/phase2_probe_round2/board_16px_grey_sheet.png)

*On dark grey, the output shows the map's regions as tiles of different brightness.*

![Background brightness against request](../figures/phase2_probe_round2/grey_background_vs_D.png)

*Median background brightness of each region (away from its light) against the request there.*

The input background is a uniform 0.05 (linear). In the output it rises steadily with the
request, to about 0.40 at D = 40 (correlation 0.93–0.95). On black the same effect is present
but small (0.001 → 0.003–0.007). On texture it is absent: the mean brightness of every textured
patch stays within ±10% of the input.

Our reading: BokehNet treats the defocus map partly as an image to be rendered. Where the input
has nothing to blur (a flat area), the map's own pattern leaks into the output as brightness.
Where there is texture, the map is used as intended.

The faint shape at the bottom left of the black boards is the same in round 1 and round 2.
Both used noise seed 0, so the invented structure comes from the starting noise, not from the
lights.

## 3. Texture

![Texture summary](../figures/phase2_probe_round2/texture_r_vs_D.png)

*Both cards on one plot. Squares: bark under a constant map, mean ± spread of nine 261 px
patches. Hollow circles: brick cells blurred completely flat, which cannot be measured.*

| Requested D | 0 | 4 | 6 | 8 | 16 | 40 | 65 | 80 | 100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bark, grid (round 1): r | 2.7 | 6.7 | 12.1 | 16.6 | – | 59.0 | 115.2 | – | – |
| Bark, constant map: r | – | – | – | – | – | 74 ± 3 | 106 ± 6 | – | – |
| Brick, grid: r | 1.7 | 4.7 | 9.7 | 11.5 / 12.5 | 27.9 | 64.5 | flat | flat | flat |
| Bark, r ÷ 2D | – | 0.84 | 1.01 | 1.04 | – | 0.93 (const) | 0.81 (const) | – | – |
| Brick, r ÷ 2D | – | 0.59 | 0.81 | 0.72 / 0.78 | 0.87 | 0.81 | – | – | – |

**Radius, not diameter, on both materials.** Every measurable brick cell is closer to 2D than to
D.

**But the gain is not the same.** At the same requests, brick is blurred about 20% less than bark.
With one seed per card we can't yet tell whether this is the material or the model's
randomness. The sweep (4 cards × 3 seeds) is designed to separate the two.

**Large requests fall short, and the shortfall grows.** Constant maps over large patches give a
much surer answer than round 1's grid cells. On bark, r = 0.93 × 2D at D = 40 and 0.81 × 2D at
D = 65. The round-1 grid reading at D = 40 (59 px, 0.74 × 2D) was low because its 101 px patch
was almost uniform. The nine patches of one constant map agree to within 4–6%. That spread,
within a single run, is a first estimate of how much a reading varies with the texture under
the patch.

**Zero is never quite sharp.** D = 0 gives 1.7 px on brick and 2.7 px on bark.

### The ruler's ceiling

![Brick error curves](../figures/phase2_probe_round2/card_01_error_curves.png)

*For each brick cell: how badly each trial blur explains the output (lower is better). At D = 80
and 100 (centre and top right) there is no clear minimum: the error just keeps falling, because
the output patch is flat and any very large blur matches it.*

At D = 80 and 100, the brick cells are blurred until they are flat colour. The ruler then finds
no proper minimum. At D = 100 it returns 220 px, the largest size it tries, and reports a
confidence of 0.94, because its confidence score compares the best fit to the typical fit, and
very small trial blurs fit a flat patch very badly. **Both numbers are meaningless here.** On a
101 px grid cell, blurs much above about 100 px can't be measured at all.

## 4. Conclusions

1. **Points: BokehNet has no working "point light → disc" behaviour in probe mode.** Lights stay
   sharp or vanish, whatever their size or background. With this setup a response curve for
   points can't be measured: there is no growing disc to measure. This is itself a central
   finding: BokehNet's blur depends on content, and small bright highlights (exactly what makes
   bokeh recognisable) are where it departs most from a lens.
2. **Flat areas take on the map's pattern as brightness**: an artefact that a user feeding
   BokehNet a non-smooth map would see in skies, walls or other plain regions.
3. **Texture: the map unit is a radius**, with a material-dependent gain (about 0.8–1.0 × 2D) and
   a shortfall that grows at large requests (0.81 × 2D at D = 65 on bark). Both must be pinned
   down by the sweep with three seeds.
4. **Measurement limits**: grid cells can measure requests up to about D = 40. Higher requests
   need constant maps on large patches, and a reading whose minimum sits at the end of the
   trial range must be recorded as "too blurred to measure", not as a number.

## 5. What this means for the sweep (decisions for the team)

| Decision | Options | Our recommendation |
| --- | --- | --- |
| Points in the sweep | (a) leave them out of the r-against-D fit and report the survival/growth result above as the points finding; (b) keep running Voronoi boards and record survival and growth per level | (a), possibly with (b) on the 16 px boards for one more seed, to show the behaviour is stable |
| Highest grid level | cap grid maps at D = 40, and measure 50–100 only with constant maps on 261 px patches | cap at 40 |
| Unmeasurable readings | flag any reading whose error minimum is at the edge of the trial range, and exclude it from fits | flag and exclude |
| Constant maps | extend from 2 cards to all 4 cards × (50, 65, 80, 100), to pin down the high-D shortfall and the material effect | extend, if GPU time allows (about 16 runs, 30 min) |

Under the decision table, this is row 3: **different curves for points and texture**. Content
matters, so Phase 4 (a content-aware correction) becomes the key phase. Phase 3 should also
consider whether a single texture curve is enough, given the bark/brick difference.
