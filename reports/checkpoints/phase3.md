# Checkpoint 3

**Status: Steps 1–4 done (2026-12-20). For Step 1, the answers were drafted by Claude at the students' request, and the
students confirmed all four choices (see "Decisions" at the end).**

## Step 1: thinking through the inversion

### The idea

Phase 2 measured the curve g: ask for D, get a blur of r = g(D) pixels. Correction A reads it
backwards: we want a blur r\*, so we ask for the D whose measured result is r\*.

Example: we want r\* = 20 px.

- Without correction, we trust the units (D is a radius) and ask for D = 20 / 2 = 10. BokehNet
  under-blurs, so we get about 17.5 px.
- With Correction A, we find 20 px on the curve's r axis and read off D = 11.2. On average, that
  gives 20 px.

Reading backwards gives one clear answer only if the curve always rises and reaches the r\* we
want. The four questions are about the places where that fails, or where the curve itself is in
doubt.

### First: which blurs will we actually ask for?

This decides which questions matter. We took the 17 planes of our 4 calibration texture scenes under
all 6 lens configs (102 plane/lens pairs, each counted once, whatever its area):

| desired blur r\* | share | where it falls on the curve |
| --- | --- | --- |
| below 2.2 px | 18% | below g(0): as sharp as BokehNet gets |
| 2.2 to 13.2 px | 43% | the dead zone (D between 0 and 8) |
| 13.2 to 65.8 px | 39% | the reliable part (D = 8 to 40, grid maps) |
| above 65.8 px | 0% | the part measured with constant maps (D ≥ 50) |

The largest r\* is **56 px**. Two consequences:

- **The dead zone is the main case.** Question 3 matters most.
- **The top of the curve is never used** in these scenes. The sparse data at D = 80–100 and the
  step between map types at D = 40–50 don't affect Correction A here.

### Q1. Flat steps: which D do we pick?

**The problem.** An isotonic fit may never go down. When noisy averages do go down, it replaces
them with one shared value, which makes a flat step. On a flat step several D give the same r, so
"which D gives this r?" has no single answer. `numpy.interp` also expects strictly increasing
values and gives no useful guarantee on ties.

**Where it happens.** In one place only: curve b reads 3.68 px at both D = 2 and D = 4. Curves a
and c have no flat steps.

| Option | For | Against |
| --- | --- | --- |
| Smallest D (2) | the gentlest change to the map | always leans to one side of the step |
| **Midpoint (3)** | no lean to either side; simple | the value is a convention, not a measurement |
| Smooth curve through the steps | no corners | adds a shape that the data don't show |

**Recommendation: the midpoint.** Merge each flat step into one point at its middle D, then
interpolate linearly. The curve becomes strictly increasing and each r has one D. With curve c
this changes nothing today, but the code stays correct if we refit.

### Q2. Unreachable requests: what do we return?

**Above g(100) = 165 px: return D = 100.** The code clips the map at 100, so this is the closest
we can get. Extending the line further would only produce values that get clipped.

- *Which pixels:* objects very close to the camera with a wide aperture. In our scenes, none.
- The background is not such a case. At infinite depth the blur levels off at K / focus distance:
  26 px at most in our configs (focus 1.5 m, f/1.8). The largest blurs come from **near**
  objects in front of the focus plane.

**Below g(0) = 2.2 px: return D = 0.** Even when asked for no blur, the output measures about
2.2 px. This is the softness floor, and no D goes below it.

- *Which pixels:* those on or near the focus plane (18% of our planes).
- The error there is at most about 2 px, and no map can remove it. For the report, note that A
  and the naive map differ only slightly here.

### Q3. Dead zone: curve a, b or c?

**What happens there.** Below D = 8 the regions split into two groups: some blur properly, others
stay sharp at 2–3 px. At D = 4, 2 of the 7 regions blurred (6.1 and 8.3 px) and 5 stayed sharp
(about 2 px). The right panel shows the two groups.

![What each option asks for, and the cells behind it](../figures/phase3_step1_options.png)

The three curves answer different questions:

- **a** uses only D ≥ 8, so it has no answer for r\* below 13 px. We need a rule for that part. The
  simplest is to hold D at 8.
- **b** averages the two groups: "what blur do I get *on average*?"
- **c** uses only the regions that blurred: "what blur do I get *if it blurs*?" The chance of
  blurring is stored separately as P(blurred | D).

**Example: we want r\* = 6 px.**

| Option | asks for D | if the region blurs | if it stays sharp |
| --- | --- | --- | --- |
| no correction | 3.0 | about 6 px | 2–3 px |
| a, held at 8 | 8.0 | about 13 px: twice too much | rare |
| b | 5.2 | about 9 px: too much | 2–3 px |
| c | 3.1 | about 6 px: correct | 2–3 px |

b aims for the right average by making the blurred regions too blurry, to balance the sharp ones.
But no region looks like the average: each one is either too blurry or too sharp. c gets the
blurred regions right and accepts that some stay sharp.

**Trade-offs**

| | For | Against |
| --- | --- | --- |
| **a** | uses only reliable data | no answer for 61% of our planes; holding D = 8 blurs things that should be nearly sharp, including the subject in focus |
| **b** | right on average; a larger D also makes blurring more likely (63% against 34% at r\* = 6) | over-blurs the regions that do blur; its average depends on our probe's mix of sharp and blurred regions, which a real scene need not share |
| **c** | correct size when blur happens; close to the naive map for tiny blurs, so it does little harm near focus | does nothing about regions that stay sharp, so it under-blurs on average; its low end rests on 9 blurred cells (3, 2 and 4 at D = 2, 4 and 6) |

**A check on our own data.** We fitted each curve on three cards and scored it on the fourth, in
turn. The score is the expected error |r − r\*| in px:

| r\* | no correction | a (held at 8) | b | c |
| --- | --- | --- | --- | --- |
| 4 | 1.1 | 9.0 | 2.2 | 1.3 |
| 6 | 2.8 | 7.4 | 3.9 | 3.0 |
| 8 | 4.7 | 5.8 | 4.5 | 4.6 |
| 10 | 5.6 | 4.6 | 4.8 | 5.1 |
| 12 | 5.8 | 3.6 | 3.9 | 4.2 |
| 20 | 4.9 | 3.7 | 3.7 | 3.7 |
| **all 102 planes** | **3.68** | **6.90** | **3.39** | **3.28** |

- **a is clearly the worst** over our scenes, although it is the best at r\* = 10–12.
- **b and c are nearly tied.** c is better up to about 6 px and b from about 8 to 12 px. Each wins
  on 2 of the 4 cards, so 0.1 px is not evidence that c is better.
- From 13 px up, the three are identical.

**Recommendation: c.** The scores rule out a but don't separate b from c, so the choice rests on
the reasoning:

1. c has a clear meaning: "the right size, when BokehNet blurs at all".
2. It stays gentle near the focus plane, where extra blur is easiest to notice.
3. It keeps two failures apart: wrong size (A can fix it) and no blur at all (A can't). The
   second is what Correction B could target, so c gives Phase 4 a cleaner starting point.

**When to choose b instead:** if the goal is the right average blur (no bias) rather than the
right size in each region that blurs.

**One detail for c.** It has no reading at D = 0, because no region blurs there. We add the
measured sharp value as its first point (D = 0, r = 2.2 px), so the correction rises smoothly
from 0. P(blurred | D) is not used in the inversion. We use it to explain leftover errors.

### Q4. Isotonic curve or straight line?

| | For | Against |
| --- | --- | --- |
| **Isotonic** | follows the data; assumes only that more D means more blur | follows some noise too, with only 5–7 cells per level |
| **Line** (r = 1.675·D + 1.57 for c) | smooth, two numbers, averages out noise | assumes a shape; 7.5 px too low at D = 50 and 6 px too high at D = 80 (line b) |

On the held-out cards, the two are tied:

- As a correction over all 102 planes: isotonic 3.28 px, line 3.30 px.
- As a prediction of r on grid cells from D = 8 to 40, the line is slightly **better**: 3.9 px
  against 4.3 px. Some of the isotonic curve's wiggles are therefore probably noise.

**Recommendation: isotonic.** The accuracy is equal in our range, and the isotonic curve also holds
for larger blurs, where the line misses. The line is a reasonable alternative if you prefer
simplicity. Either way, the report must say which one we used.

### What to expect in Steps 3 and 4

Writing this down before seeing the results:

- **The typical error should drop only a little:** about 3.7 → 3.3 px over all planes. Most of
  what remains is the sharp-or-blurred split and the differences between textures, which a single
  curve can't fix.
- **The gain should show from about 13 px up,** mainly as less bias: BokehNet's ~15% under-blur
  should mostly disappear.
- **Below about 6 px, A and no correction should look the same,** because c asks for almost the
  same D.

A small overall gain would therefore not mean that the code is wrong. Look at bias, and at small
and large r\* separately.

**Limits of these numbers.** They come from 4 cards, with errors between measured D levels
interpolated. Probe maps also have flat squares of one D, unlike real depth maps, and whether a
region blurs depends on the rest of the map. The closed loop is the real check.

Reproduce: `python scripts/reports/phase3_step1_inversion.py` (no GPU; calibration data only).

## Step 2: Correction A in code

- `maps.physical_r_star`: depth + lens → desired blur r\* per pixel (thin lens). Pixels without an
  object get the blur at infinity and must stay out of the metrics (`np.isfinite(depth)`).
- `maps.naive_defocus`: r\* / 2, the uncorrected request. `maps.load_scene`: loads a scene for runs
  and measurements, and refuses the test scenes.
- `response.invert_response`: the inverse of curve c, following the decisions below.
- `correction.correct_none` and `correction.correct_A`: the two methods compared in Steps 3–4.
- Curve c's file gained one value, `r_sharp` = 2.16 px (the mean reading at D = 0), where the
  inverse starts. The fit itself did not change.

![Curve c and its inverse](../figures/phase3_inverse.png)

| r\* (px) | 2 | 5 | 10 | 15 | 20 | 30 | 40 | 56 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D, no correction | 1.0 | 2.5 | 5.0 | 7.5 | 10.0 | 15.0 | 20.0 | 28.0 |
| D, Correction A | 0.0 | 2.4 | 6.1 | 8.9 | 11.2 | 17.6 | 22.6 | 33.1 |

Tests pass on the laptop, except `tests/test_wrapper_cpu.py`, which needs torch and was not run.
The laptop's OpenCV can't read EXR files, so run Step 3 on the cluster.

## Step 3: one closed-loop example

Report, updated as we go: [phase3_closed_loop_once.md](../experiments/phase3_closed_loop_once.md).

- Blender matches r\* on all five planes, so the setup is right.
- Median error: 7.7 px without correction, 6.8 px with A. A fixes the most blurred plane. Two planes
  stay sharp (dead zone), and two get far too little blur at D = 10–13.
- **Cause: tiled denoising** (both checks fixed before the untiled run are met). Untiled, with the
  same maps, the mean error without correction is 3.0 px, against 9.2 px tiled and 7.2 px tiled
  with A.
- **Decided: switch to untiled** (see "Decisions").

## Step 4: untiled sweep, new curve, closed loop on all calibration scenes

One job, `jobs/phase3_untiled.sh`, in three stages. It can be stopped and restarted.

| Stage | What | Runs |
| --- | --- | --- |
| sweep | the Phase 2 sweep again, untiled: same cards, maps and seeds | 40 |
| fit | the same fit, on untiled readings | – |
| loop | 4 texture scenes × 6 lens settings, without correction and with A, untiled | 48 |
| | `points_00`, without correction and with A, untiled | 2 |
| | reference: the 4 texture scenes × 6 settings, no correction, **tiled** (Genfocus's default) | 24 |

- **One change to the ruler:** constant maps are measured with trial blurs up to 340 px instead of
  220 px, because untiled blur at D = 100 may exceed 220 px.
- **How we compare:** one value per plane and lens setting (the median of its patches), on the planes
  that every method could measure.
- **What would make A a success,** fixed before the run: a smaller median error than untiled BokehNet
  without correction, and a bias closer to zero.
- As in Step 3, this is a check on calibration scenes. The honest test is Phase 5.

### Results

**The curve** (`reports/response/response_texture_untiled_c.json`):

![Untiled and tiled curves](../figures/phase3_untiled_curve.png)

| D | 2 | 4 | 6 | 8 | 12 | 16 | 20 | 25 | 30 | 40 | 50 | 65 | 80 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r (px) | 4.9 | 9.1 | 11.4 | 18.6 | 25.8 | 36.0 | 43.1 | 56.0 | 68.2 | 80.0 | 133.9 | 167.4 | 209.2 |

- The dead zone is almost gone: a 50% chance of blur at D ≈ 1.2, against 4.3 tiled.
- No reading at D = 100 passed the confidence rule (0 of 36), so the curve ends at D = 80.
- The jump from 40 to 50 is mostly the change from grid to constant maps. Untiled constant maps on
  bark and brick give about 2.45 px per unit at D = 30, 50 and 65.

**The closed loop** (96 of 102 planes measured by every method, seed 0):

![Full closed loop](../figures/phase3_closed_loop.png)

| | Median error | Mean error | Bias |
| --- | --- | --- | --- |
| tiled, no correction | 2.61 px | 4.48 px | −3.24 px |
| untiled, no correction | 0.9901 px | 1.49 px | +0.73 px |
| untiled, Correction A | 0.9899 px | 1.22 px | −0.16 px |

| r\* | Planes | Median error, none → A | Bias, none → A |
| --- | --- | --- | --- |
| under 2.2 px | 14 | 1.46 → 1.45 px | +1.26 → +1.25 px |
| 2.2–13.2 px | 42 | 0.77 → 0.77 px | −0.26 → −0.21 px |
| 13.2–30 px | 28 | 1.04 → 0.79 px | +0.63 → −0.51 px |
| 30–56 px | 12 | 3.29 → 2.29 px | +3.82 → −0.78 px |

- **Success rule:** the bias passes. The median passes only by 0.0002 px, so we call it a tie.
- A is better on 55 of 96 planes. It helps at large blurs, and changes little below 13 px.
- **Front or behind:** no clear difference without tiles, at similar blur sizes.
- **Point lights:** 11 of 38 measurable without correction, 9 with A, and still 12–18 px off.

**Open:** what A should do above the curve's top (209 px). Today it jumps from D = 80 to D = 100.

## Decisions we made

Confirmed by the students on 2026-12-20, before any closed-loop result:

| Question | Decision |
| --- | --- |
| Q1 Flat steps | merge each step at its middle D, then interpolate |
| Q2 Unreachable r\* | above g(100): D = 100; below g(0) = 2.2 px: D = 0 |
| Q3 Dead zone | curve **c**, with (D = 0, r = 2.2 px) as first point |
| Q4 Curve type | isotonic |

- 2026-12-20: run `texture_00` once **untiled** before Step 4, as a diagnostic only. This is an
  exception to the rule "untiled only for the Phase 2 comparison". Measured runs stay tiled.
- 2026-12-20: **switch to untiled** for the curve, both corrections and the final evaluation,
  without a confirmation run on more scenes first. The sweep and fit are repeated untiled.
- The choices made earlier stay fixed for the new curve, before we see it: confidence ≥ 0.7, no
  texture-energy filter, midpoint, clipping, curve c, isotonic. `NAIVE_UNITS` stays "radius", because it
  comes from BokehMe's definition and not from our data.
- 2026-12-20 (students, after the Step 4 results): **untiled BokehNet counts as correct, and needs no
  correction.** Basis: a median error of 0.99 px on 4 scenes × 6 lens settings, for blurs up to 56 px, with one
  seed. Known limits: above 30 px it draws about 4 px too much, and on the first 2 cluttered training scenes it
  blurred 2–9 px more than its curve predicts.
- 2026-12-20 (students): **Corrections A and B now target the tiled mode,** the Genfocus default. This
  reverses the switch to untiled for A, B and the final evaluation. Untiled becomes the reference. Analysis:
  [tiled_correction_analysis.md](../experiments/tiled_correction_analysis.md).
- 2026-12-20 (students, later the same day): **handle both modes.** This replaces the two decisions above. On the 120
  training scenes untiled BokehNet blurs 16–27% too much (`scripts/reports/untiled_training_scenes.py`), so it
  isn't correct everywhere. Tiled and untiled each get their own curve, Correction A and Correction B.
