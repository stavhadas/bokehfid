# Experiment: a first look at how BokehNet follows its defocus map

*Phase 2, Step 3, round 1. One texture card and one point board, one run each.*
*How the blur is measured is explained in [measurement_method.md](../measurement_method.md).*

## Summary

We asked BokehNet for known amounts of blur in different parts of an image and measured what it
drew.

- **On texture it works, and the map unit is a radius**: a request of D produces a blur about 2D
  pixels wide, within 5% for mid-range requests. A user who reads D as a diameter gets about
  twice the blur they asked for.
- **It never gives a sharp result, and it ignores the smallest requests**: D = 0 still blurs by
  about 2.7 px, and D = 2 and D = 4 both give about 6.5 px.
- **Large requests may fall short** of 2D (0.74–0.9 × 2D at D = 20–65), but these readings are the
  least certain.
- **Blur stays where the map puts it**: it does not leak across a change in the map.
- **Small points of light are not blurred, they are erased.** Our point boards (spheres 2–3 px
  wide) therefore can't measure BokehNet. On their black background the model also invented
  faint shapes that are not in the input.

The texture design is ready for the full sweep. The point boards are not, so the sweep waits for
round 2, which tests larger and brighter points.

## 1. Why this experiment

The project asks how faithfully BokehNet renders the blur its defocus map requests. The full
answer is a **response curve**: requested blur D against measured blur r, over many regions,
scenes and random seeds. That sweep costs about two GPU-hours.

Before spending it, we ran the whole chain once per type of content. A wrong unit, a wrong
convention, or a design that doesn't work shows up here after two minutes instead of after two
hours. We wanted five answers:

1. Does the measured blur grow with the request at all?
2. Is a map unit a **radius** (r ≈ 2D) or a **diameter** (r ≈ D)? Phase 0 suggested a radius.
3. What does a request of zero give: a sharp image, or some leftover softness?
4. Does BokehNet turn a point of light into a disc, as a real lens does, or into another shape?
5. Does blur requested in one region spill into its neighbours?

## 2. The idea: probing the model like an instrument

Normally BokehNet's map is computed from scene depth. Here we **design the map ourselves**, the
way one tests an amplifier by feeding it known signals: we choose a blur level for each region,
run the model, and read the blur back off the output. Depth plays no role.

To learn a lot from one expensive run, each image carries **many levels at once**, assigned to
regions at random. Random placement matters: if large requests were always in the same corner,
or always next to the same neighbour, a property of the position could look like a property of
the level.

Two kinds of content behave differently under blur, so we tested both:

| | Texture card | Point board |
| --- | --- | --- |
| Scene | a photo texture (tree bark) filling the frame | 38 small glowing spheres (2–3 px) on black |
| Map | a 3 × 3 grid, one level per cell | each sphere's surrounding area gets one level |
| Levels tested | 9 levels from 0 to 65 | 0 to 40, 3–6 spheres per level |
| How the blur is read | which disc blur of the sharp patch best matches the output, in the middle of each cell, away from its edges | the size of the bright spot each sphere becomes |

Both readings are a **diameter in pixels**, so they can be compared. The middle of each cell is
kept about 120 px from the cell edges, so blur from a neighbouring cell can't reach it.

Everything was run with the model's standard settings (28 steps, tiled processing, one fixed
random seed). One run took about 2 minutes and 34 GiB of GPU memory, as planned.

## 3. Results: texture

![Card overview](../figures/phase2_probe_round1/card_sheet.png)

*Top: the sharp input, its depth (unused here), and the requested map. Bottom: BokehNet's output,
the output with "requested / measured" on each cell, and measured blur against request.*

| Requested D | 0 | 2 | 4 | 6 | 8 | 12 | 20 | 40 | 65 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured r (px) | 2.7 | 6.5 | 6.7 | 12.1 | 16.6 | 22.9 | 36.0 | 59.0 | 115.2 |
| r ÷ 2D | – | 1.61 | 0.84 | 1.01 | 1.04 | 0.96 | 0.90 | 0.74 | 0.89 |
| Confidence | 0.92 | 0.97 | 0.98 | 0.97 | 0.98 | 0.94 | 0.92 | 0.79 | 0.88 |

![Measured against requested](../figures/phase2_probe_round1/card_r_vs_D.png)

**The blur follows the r = 2D line, not r = D.** Between D = 6 and 12 the measured blur is within
5% of 2D. This is what one expects if the model's training data defined the map value as a blur
*radius* (BokehMe, which Genfocus builds on, does).

**Zero is not sharp.** A request of 0 gives 2.7 px of blur. The model always softens the image a
little, even where it is told not to (Phase 0 saw this as a 36 dB difference between input and
"no-blur" output; now it has a size).

**There is a dead zone at the bottom.** Requests of 2 and 4 both give about 6.5 px. Below about
D = 5, the model doesn't distinguish small requests. A plausible cause: the model sees the map
at a resolution of 16 × 16 pixel blocks, which is too coarse to express a blur of a few pixels.

**Large requests are less certain.** The confidence column says how clearly one blur size explains
the output better than the others. The figure below shows why it drops at D = 40 and 65: when a
101 px patch is blurred by 60–120 px, it becomes nearly uniform, and a wide range of blur sizes
fit it about equally well. So "r falls short of 2D at large D" is a hint, not yet a finding.

![Error curves](../figures/phase2_probe_round1/card_error_curves.png)

*For each cell: how badly each trial blur size explains the output (lower is better). The blue
line is the best size. Narrow, deep dips (small D) are sure readings; wide, shallow ones (D = 40,
65) are not.*

**No leakage.** In the output, each blurred cell ends at a straight, sharp edge exactly where the
map changes, and the sharp middle cell stays sharp up to its border. BokehNet applies the
requested blur locally; it does not let blur spread across the map's boundaries. (A real lens
would: an out-of-focus region in front of a sharp one spills over it. That is a different
question, for the physical scenes of later phases.)

## 4. Results: points of light

![Point board overview](../figures/phase2_probe_round1/points_sheet.png)

*Top: the input (tiny white spheres on black), depth, and the requested map. Bottom: the output,
the overlay, and measured blur against request. Orange crosses are spheres that could not be
measured.*

Only 7 of 38 spheres could be measured, all with requests of 4 or less, and those were just the
sharp sphere itself (about the same 2–3 px as in the input). For every request of 6 or more
**there was no disc to measure**.

**The light is gone, not spread out.** Blur moves light around but doesn't remove it, so we can
predict how bright each disc should be: the sphere's light spread over a disc 2D wide.

| Requested D | 6 | 8 | 12 | 16 | 20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Expected disc brightness (linear) | 0.036 | 0.028 | 0.013 | 0.008 | 0.005 |
| Brightest pixel actually found | 0.0004 | 0.0011 | 0.0003 | 0.0005 | 0.0012 |

At D = 6 the expected disc would be clearly visible (about 52 of 255 on screen). The output holds
1–10% of that. BokehNet **erased** the points rather than blurring them.

![Radial profiles](../figures/phase2_probe_round1/points_profiles.png)

*Brightness against distance from the sphere centre. A blurred point would be a flat top that
drops at the disc's edge. Only the smallest requests show a peak at all.*

**It also invented things.** The input is black except for the spheres (0.03% of pixels above
10/255). In the output, 26.5% of pixels are above that level: faint grey shapes appear on the
black background (bottom left of the output). Given an almost empty image, the generative model
fills it with something.

**Why this probably happens.** The spheres are tiny and, in an 8-bit image, no brighter than plain
white. In real photos, the points that become bokeh balls (lamps, sun glints) are far brighter
than anything else and usually larger. To a model trained on photos, a 2-pixel white dot on black
looks more like noise or a star than like a light source. There is also a limit of the format
itself: even a perfect blur would spread such a small amount of light so thin that by D ≈ 25 it
falls below one 8-bit step.

## 5. Conclusions

| Question | Answer |
| --- | --- |
| Does r grow with D? | Yes, on texture, steadily from D ≈ 5 to 65. |
| Radius or diameter? | **Radius**: r ≈ 2D. |
| What does D = 0 give? | 2.7 px of blur, not a sharp image. Requests below about 5 give about 6.5 px. |
| Disc or another shape? | Can't be judged yet: the points were erased, not blurred. |
| Leakage between regions? | None. Blur stays inside the region the map assigns it to. |

What this means for the project:

- The **naive conversion** a user would apply (desired blur diameter r* → map value) should treat
  the map as a radius: D = r* / 2. Its remaining errors are what Corrections A and B try to fix.
- The model already has **systematic errors worth correcting**: a floor at zero, a dead zone for
  small requests, and possibly a shortfall at large ones.
- **Points of light are a real weakness**, not just a problem with our test: BokehNet doesn't turn
  small, faint highlights into bokeh. Whether it does so for larger, brighter ones is the next
  question.

## 6. Next: round 2

| Test | What it answers |
| --- | --- |
| New point boards: the same positions with **8 and 16 px** spheres, on **black** and on **dark grey** | Does BokehNet blur larger, brighter points into discs? Does a non-black background stop it from inventing structure? (A 16 px sphere carries about 41× the light of a 2.5 px one.) |
| The old board with the **same request everywhere** (D = 8) | Do the small points vanish even without changes in the map around them? If so, the content is the cause, not the map. |
| The bark card with the **same request everywhere** (D = 40 and 65), read over larger patches | Is the shortfall at large D real? Larger patches give much surer readings. |
| A **second texture** with the grid map | Are the radius convention and the floor the same on a different material? |

The full sweep starts once the point question is settled: either points work on the new boards,
or we drop points from the sweep and report this result as the finding about points.
