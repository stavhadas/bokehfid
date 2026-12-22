# Checkpoint 3

**Range (2026-12-22): A is built and judged for wanted blur up to 56 px (D ≤ ≈33). Larger blur, including the check
with stronger virtual lenses, is the optional Phase 6.**

**Status: Steps 1–4 done (2026-12-20). Step 6 (untiled refit): code and tests done and the success rule fixed. The
weighting is decided (1a, 2026-12-22) and the curve is fitted; the validation loop is done (36 runs) and the scene-curve A passes the rule. Step 7 (tiled): done
(2026-12-22). The anchor test chose 16 px, the tile model is fitted, and the tiled closed loop (72 runs) ran: none of
the three tiled A's passes the rule (all fail at 30-56 px), all three are reported, and the tile-aware A is tiled B's
base (students). **Phase 3 is finished.** For Step 1, the answers were drafted by Claude at the students' request, and the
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

## Step 6: untiled, refit A on the training scenes

**Goal.** Today's untiled A comes from flat cards. On the 120 training scenes untiled BokehNet blurs 17–27% too much,
more than the card curve says. We fit the same kind of curve on the **train** split (102 scenes) and check it in a
closed loop on the **validation** split (18 scenes), against no correction and the card-curve A.

**Fixed before any result (students, 2026-12-22):**

- **Success rule.** The scene-curve A succeeds if, against the card-curve A, its typical error is smaller at 13–30 and 30–56 px,
  its bias is closer to zero, and it is no more than 0.3 px worse at 2–13 px. Typical error is the median over runs
  of each run's median |r − r\*|, on patches valid in all three outputs. The few patches above 56 px (cameras 0–1
  reach r\* ≈ 66 px) are not judged. Large blur belongs to Phase 6 (decision of 2026-12-22).
- **Data: cameras 0–1 only** (collect-a and collect-b, D up to 33). collect-c (camera 2, D 33–100) was sent on
  2026-12-22, but the same day we decided that Phases 3–5 stay at D ≤ ≈33, so it is kept in `data/collect_large`
  for Phase 6 and never copied into `data/collect_wide`. Where the data has gaps, the curve interpolates. Above the
  last bin of D with ≥ 5 runs, it is the card curve, scaled to meet the fit there. How exactly to join it is no
  longer a decision for Phase 3, since Phases 3–5 don't use that part.
- **Weighting:** first 1b (each run counts equally in each 1-unit bin of D). After the trial fit below, the students
  chose **1a** on 2026-12-22: every patch counts equally, each bin of D reduced to its median.
- Unchanged from Step 1: valid patches only (the Phase 4 rule), isotonic, curve c (blurred patches, start at the card
  curve's r_sharp = 2.05 px), midpoint for flat steps, clipping.

**Built** (no GPU): `src/bokehfid/refit.py` (loading patches with a cache, weights, the fit, the join, the 5-fold
check, the band table, "valid in all outputs"). Also `scripts/refit_untiled_A.py`, `scripts/closed_loop_val.py` with
`jobs/phase3_refit.sh`, and `scripts/analyze_val_loop.py`. Tests: `tests/test_refit.py`, `tests/test_closed_loop_val.py`
(collect → loop → score, with a fake BokehNet).

### A trial fit on cameras 0–1 found a problem with the weighting

The trial used cameras 0 and 1, as every Phase 3 fit does now. It was scored by 5-fold cross-validation by scene
**on the train split only**. Typical error in px (bias in brackets):

| Fit | 2–13 px | 13–30 px | 30–56 px |
| --- | --- | --- | --- |
| Card-curve A | 1.38 (+0.77) | 2.37 (+1.27) | 5.60 (+4.56) |
| 1b: each run equal per bin, isotonic | 2.27 (−1.26) | 2.90 (−1.11) | 4.68 (−0.65) |
| 1b, with each (run, bin) reduced to its median | 2.02 (−1.07) | 2.91 (−0.89) | 4.60 (−0.64) |
| 1a: each patch equal, per-bin medians | 1.22 (+0.22) | 2.68 (+0.11) | 4.52 (−1.08) |
| 1a, also with the sharp patches | 1.15 (+0.33) | 2.68 (+0.12) | 4.52 (−1.08) |

- **With 1b the curve asks for too much blur at small D** (negative bias). Under the success rule it would fail at
  2–13 px (0.6–0.9 px worse, against 0.3 allowed). The cause is the weighting itself, not the mean-vs-median question:
  reducing each run's bin to its median barely helps. A likely reason: runs with few patches in a bin are mostly small
  objects and edges, where readings run high. 1b gives each of them a full vote.
- **With 1a (each patch equal) the bias is close to zero,** and it beats the card-curve A at 2–13 and 30–56 px. At 13–30 px
  it is worse than the card-curve A (2.68 against 2.37 px), so 1a would also fail the rule, by its first condition. In this
  estimate no variant passes the rule. It is only an estimate: it scores each curve on the uncorrected outputs, not
  in a closed loop.
- **The join at the top jumps.** The last bin with ≥ 5 runs (D 32–33) reads high. The card curve gets scaled by 1.49
  above it, and at 56+ px the bias is about −7 px. Phases 3–5 don't use that part of the curve, so this is left to
  Phase 6.
- The trial's script also printed its prediction for the validation runs. Claude saw it, but it played no part in
  the table above or in the options. The final prediction will be printed with the curve the students choose,
  fitted on cameras 0–1.

**Decided 2026-12-22 (students): 1a, each patch equal, through the median of each 1-unit bin of D.**

### The final curve (1a, cameras 0–1, train split)

`python scripts/refit_untiled_A.py --weights patch_median` wrote
`reports/response/response_texture_untiled_train_c.json` and `reports/figures/phase3_refit_curve.png`. The data
reaches D = 33; above it the card curve is scaled by 1.18 (not used in Phases 3–5). The new curve against the card
curve: D = 10 → 23.3 px (card 22.2), D = 20 → 50.1 px (43.1), D = 30 → 71.7 px (68.2).

A first run used the script's plain `patch` option, an isotonic fit straight through all patches. That is not the
variant the students chose (its 5-fold numbers were 1.42 / 2.81 / 4.84 px), so the `patch_median` option was added
to match the trial's 1a row. Its 5-fold numbers are the trial's: 1.22 / 2.68 / 4.52 px.

**Prediction for the validation runs** (the curve scored on their uncorrected outputs, not a closed loop), typical
error in px (bias in brackets):

| | 2–13 px | 13–30 px | 30–56 px | 56+ px (not judged) |
| --- | --- | --- | --- | --- |
| No correction | 1.24 (+1.24) | 3.62 (+3.62) | 10.99 (+10.99) | 15.84 (+15.50) |
| Card-curve A | 1.33 (+0.82) | 2.42 (+1.74) | 8.38 (+5.54) | 8.99 (+7.61) |
| New A (1a) | 1.13 (−0.23) | 1.92 (−0.52) | 5.31 (−0.80) | 6.72 (+2.11) |

On paper the scene-curve A passes all three parts of the rule on the validation runs. The 5-fold estimate on the train split
did not pass at 13–30 px (2.68 against 2.37), so the two estimates disagree there. The closed loop decides.

### The closed loop on the validation scenes (done 2026-12-22)

`bash jobs/phase3_refit.sh` rendered the 36 validation runs (18 scenes x cameras 0-1, untiled, seed as collected)
with the card-curve A and the scene-curve A; the no-correction run is the collected one. A one-scene check first
showed the re-rendered no-correction images identical to the collected ones (maximum pixel difference 0), so the
loop reproduces the collection. `python scripts/analyze_val_loop.py` scores the 10,772 patches that are valid in
all three outputs, one vote per run in each band. Typical error in px (bias in brackets); the geometry is the
wanted map's, so every method is judged on the same patches:

| Wanted blur | Runs | No correction | Card-curve A | Scene-curve A |
| --- | --- | --- | --- | --- |
| 2-13 px | 21 | 1.24 (+1.24) | 0.79 (+0.58) | 0.69 (-0.13) |
| 13-30 px | 24 | 3.62 (+3.62) | 2.24 (+1.92) | 1.69 (+0.44) |
| 30-56 px | 23 | 10.90 (+10.90) | 7.39 (+6.02) | 3.75 (+0.50) |
| 56+ px (not judged) | 5 | 14.88 (+14.88) | 8.54 (+8.33) | 5.21 (-1.84) |

**Verdict on the rule fixed on 2026-12-22: the scene-curve A passes all three parts.** At 13-30 px its typical error
is 1.69 against 2.24 px, with the bias closer to zero (+0.44 against +1.92). At 30-56 px it is 3.75 against 7.39 px
(bias +0.50 against +6.02). At 2-13 px it is 0.10 px better, not worse. Against no correction the error at 30-56 px
falls by about two thirds (10.90 to 3.75 px).

- **The prediction was cautious.** Scored on the uncorrected outputs it gave 1.92 / 5.31 px at 13-30 / 30-56 px;
  the closed loop gives 1.69 / 3.75. The 5-fold estimate on the train split had not passed at 13-30 px, and the
  closed loop on unseen scenes does, so that estimate was the pessimistic one.
- **What is left** (3.75 px at 30-56 px, +0.44 px bias at 13-30 px) differs from scene to scene. That is what a
  content-aware Correction B has to remove, and it is the number B has to beat in Phase 4.
- **Per the rule, the scene-curve A becomes the untiled A** for Phases 4 and 5 (B's base, and the "A" row of the
  untiled final table). The card-curve A stays in the tables as the earlier version.
- The 56+ px band has 5 runs and is shown, not judged (Phases 3-5 stay below 56 px).

Figure: `reports/figures/phase3_val_loop.png` (measured against wanted blur, one dot per run and 4 px band of r*).

## Step 7: tiled, three versions of Correction A

**Decided 2026-12-22 (students): build both ideas and benchmark all of them.** In tiled mode Phase 5 compares five
methods: no correction, the card-curve A, the tile-aware A, A with anchors, and B. All three A's are judged on the 4
calibration scenes x 6 lens settings, tiled, against tiled no correction (4.48 px mean error).

| Method | What it does | Code |
| --- | --- | --- |
| Card-curve A (`A_tiled`) | inverts the tiled card curve, `reports/response/response_texture_c.json` | `correct_A` |
| A with anchors (`A_anchor`) | the same, plus a sharp window (D = 0) in each of the 9 tiles, placed where the wanted blur is lowest, so the tile rule's condition holds | `correct_A_anchor`, `tiles.place_anchors` |
| Tile-aware A (`A_tileaware`) | blur from D and the tile's lowest D: one monotone curve per band of q = lowest D / own D (below 0.3, 0.3-0.7, 0.7-1.1), mixed linearly in q; inverted tile by tile | `TileModel`, `correct_A_tile_aware` |

**Choices (students, 2026-12-22, before any result):**
- **Anchor placement:** the lowest wanted blur in each tile. Patches under a window still count in the blur error,
  and the image cost is reported next to it (SSIM and PSNR against Blender's GT around the windows; LPIPS comes with
  `metrics.py` in Phase 5).
- **Tile model:** one curve per band, as above (not boosted trees: it has to be inverted, and it has to be readable).
  It is fitted on calibration readings only: the 24 tiled closed-loop runs without correction, the Phase 2 tiled
  grid and constant maps (D <= 40), and the 8 gap runs, with every reading's D map rebuilt exactly.
- **Success rule, the same as untiled, fixed before any result:** against tiled no correction, a smaller typical error
  at 13-30 and 30-56 px, a bias closer to zero, and no more than 0.3 px worse at 2-13 px. Every A is reported
  whether it passes or not.
- **Tiled B's base:** decided after this step. **Decided 2026-12-22 (students): the tile-aware A** (see Results).

**Size of the anchor window, a rule fixed before the anchor test** (`scripts/anchor_test.py`): D = 12 everywhere on
the brick card (card_01), windows of 16, 32, 64 and 128 px at the tile centres, and a reference without windows,
measured the same way (64 px patches, stride 32). On the patches that do not touch a window and have confidence
>= 0.7, the smallest size where at least 90% are blurred (r > 3.5 px) and the median r is within 15% of the tiled
card curve at D = 12. If no size passes, 128 px is used and the result is reported as it is.

**Built** (no GPU used so far): `src/bokehfid/tiles.py` (tile geometry from Genfocus's own formula, the tiles'
lowest D blended as BokehNet blends tiles, anchor windows), the three corrections in `correction.py`,
`scripts/anchor_test.py`, `scripts/fit_tile_model.py`, the new `tiled_A` part of `scripts/closed_loop_calib.py`
(opt-in: `--only tiled_A`), the tiled tables of `scripts/analyze_closed_loop.py`, and `jobs/phase3_tiled.sh`. Tests:
`tests/test_tiles.py`, `test_anchor_test.py`, `test_fit_tile_model.py` and additions to `test_closed_loop_calib.py`.

**Two things found while building it:**
- **The tile-aware solve is a fixed-point iteration and the first version oscillated.** Taking q from the previous
  round's own D made a pixel with a big D look like it sat in a "sharp" tile, so it overshot on the next round. The
  solve now holds each tile's lowest D fixed and finds every pixel's D with q = lowest / D inside the solve. It settles
  geometrically (about 5 rounds on a model fitted from real readings, about 12 on a harsh synthetic one), so the loop
  stops on a tolerance, not after a fixed 5. A lookup table over (wanted blur, tile lowest D) makes a round cost
  about 0.5 s instead of 8 s.
- **The tile analysis' "1.2 px" was not stable.** The held-out median for the tile-aware row moved between 1.1 and
  1.4 px when the tile minima changed by 1e-15. The mean, 2.1 px, did not move. The script now rounds them
  (`reports/experiments/tiled_correction_analysis.md`).

**What the model cannot see:** its tile statistic is the 2nd percentile of D in the tile, which a small anchor
(under about 75 px) does not move. So the model says nothing about anchors; whether a window really lifts the tile
rule is what the anchor test measures.

### Results (2026-12-22)

**Anchor test** (`runs/phase3/anchor_test`, figure `reports/figures/phase3_anchor_test.png`). D = 12 everywhere on
brick:

| | No windows | Windows of 16 px |
| --- | --- | --- |
| patches blurred (r > 3.5 px) | 89% | 100% |
| median r | 15.1 px | 22.8 px |
| ratio to the tiled card curve (21.8 px) | 0.69 | 1.05 |

16 px, the smallest size on the list, passes the rule, so the anchor A uses 16 px and the larger sizes were not run.
Without windows one tile stays at about 2 px (the bimodal D = 12 of Step 5). The nine windows cover 0.15% of the image.

**Tile model** (`runs/phase3/response/tile_model.json`, figure `reports/figures/phase3_tile_model.png`): 3,022 readings
(2,724 closed loop, 229 probe, 69 gap); 693 / 755 / 1,574 per band. Held-out mean error on the 4 scenes (each predicted
from the other three): no correction 4.48 px, D alone 3.35 px, tile model **1.89 px** (the analysis had estimated
2.1). Gaps: the "nothing sharp" band has no readings at D 12-15 and 22-30; the middle band has data only up to D = 20
and is flat at 38 px above D = 25.

**Tiled closed loop**, 4 scenes x 6 lens settings, seed 0, anchor windows 16 px. Typical error in px (bias), planes
every method measured (figure `reports/figures/phase3_tiled_closed_loop.png`):

| Wanted blur | Planes | No correction | Card-curve A | Anchor A | Tile-aware A |
| --- | --- | --- | --- | --- | --- |
| 2-13 px | 41 | 2.56 (-2.58) | 2.54 (-2.05) | **1.58** (+1.49) | 2.45 (+1.77) |
| 13-30 px | 28 | 6.58 (-7.04) | 5.79 (-4.43) | 3.19 (+3.19) | **2.85** (+0.36) |
| 30-56 px | 12 | **4.33** (-2.60) | 6.10 (+3.91) | 10.27 (+8.74) | 5.50 (+5.31) |
| all (81 planes): median / mean | | 3.31 / 4.95 | 3.49 / 4.80 | **2.57** / 3.63 | 2.65 / **3.42** |

- **Verdict on the rule: none of the three passes.** Each fails at 30-56 px (error larger, bias further from 0) and
  meets the other two parts. All three are reported, as decided.
- **The stuck planes are gone with anchors and with the tile model:** planes behind the focus that want 10-23 px and
  came out at about 2 px without correction (and with the card-curve A) now follow the wanted blur.
- **The 30-56 px band is 4 planes:** the plane nearest the camera in each scene, under the 3 lenses that blur it most,
  all in front of the focus. Their tiles already hold sharper planes, so without correction they get almost the
  wanted blur; every correction raises their D by 15-20% and they overshoot. The tile model has no data there (middle
  band above D = 20).
- **Anchor A blurs too much** (+1.5 to +8.7 px): once every tile holds something sharp, the card curve's extra D is
  more than BokehNet needs. (Our reading, not tested.)
- **Image cost of the anchors** (around the windows, against Blender's GT, 24 runs): PSNR 27.80 dB with anchors,
  27.97 dB without; SSIM 0.846 and 0.799.

**Decided 2026-12-22 (students):**
- **All three tiled A's are shown** in the report and in the Phase 5 tables.
- **Tiled B starts from the tile-aware A:** best at 13-30 px with almost no bias, the lowest mean error, much less
  overshoot at 30-56 px than the anchors, and no change to the image. Not done yet: the tiled forward model is still
  built on the card curve, and its code changes later, in Phase 4.
- A mix of the three (anchors for small blurs, tile-aware for the middle, none for large) was discussed and not taken.

## Step 5: tiled, the tile rule and the gap runs

Done 2026-12-20/22; written up in [tiled_correction_analysis.md](../experiments/tiled_correction_analysis.md). With tiles,
a region gets about 105% of the wanted blur if its 512 px tile also holds something nearly sharp, and about 22% if not.
One curve could at best bring the mean error from 4.5 to about 3.4 px. Constant maps (the gap runs): from D = 15 up a
tile with nothing sharp blurs reliably (80-95% of 2D); at D = 12 the same image holds sharp and blurred parts.

## Checkpoint 3 report (final, 2026-12-22)

```txt
RESULTS
- inversion choices: flat steps merged at their middle D; above g(100) D = 100, below g(0) = 2.2 px D = 0;
  curve c (blurred cells only); isotonic. Untiled: the card-curve A (response_texture_untiled_c.json) and the
  scene-curve A (response_texture_untiled_train_c.json, refit on the train scenes, every patch equal).
  Tiled: card-curve A (response_texture_c.json), anchor A (16 px windows), tile-aware A (tile_model.json).
- closed loop on calib, texture, all 102 planes (median |r - r*| px, mean, bias), seed 0:
    tiled:   none 2.61 / 4.48 / -3.24
             card-curve A 2.81 / 4.36 / -1.43
             anchor A 2.41 / 3.37 / +2.96
             tile-aware A 2.42 / 3.20 / +1.81
             none of the three passes the rule (all fail at 30-56 px; table in Step 7)
    untiled: none 0.99 / 1.49 / +0.73;  card-curve A 0.99 / 1.22 / -0.16
- refitted (scene-curve) A on the 18 validation scenes, untiled, typical error (bias) per band:
    2-13 px 0.69 (-0.13), 13-30 px 1.69 (+0.44), 30-56 px 3.75 (+0.50); card-curve A 0.79 / 2.24 / 7.39;
    none 1.24 / 3.62 / 10.90. Passes its rule.
- point board: A changes nothing useful (untiled: 11 of 38 lights measurable without correction, 9 with A,
  still 12-18 px off). No map makes a disc.
- front vs behind focus, wanted blur 13-30 px (mean |error|, bias):
    tiled none: behind 11.6 (-11.6), front 4.3 (-3.6): planes behind sit in tiles with nothing sharp.
    tiled card-curve A: behind 9.3, front 4.3. Anchor A: behind 2.2, front 4.9 (+4.9).
    Tile-aware A: behind 3.7 (-1.3), front 2.6 (+1.6).
    untiled: no clear difference at similar blur sizes.
- fraction of pixels with unreachable r* (above saturation): 0%. The largest wanted blur is 56 px; the
  curves reach 165 px (tiled) and 209 px (untiled).
FIGURES   reports/figures/phase3_once.png, phase3_once/, phase3_closed_loop.png, phase3_val_loop.png,
          phase3_refit_curve.png, phase3_anchor_test.png, phase3_tile_model.png, phase3_tiled_closed_loop.png,
          tiled_rule.png, tiled_gap.png
SURPRISES / OPEN QUESTIONS
- Tiling, not the curve, was the main tiled error; the tile rule explains it.
- Untiled blurs varied scenes 17-27% more than flat cards; a curve fitted on them fixes most of it.
- A 16 px sharp spot per tile is enough to lift the tile rule on a flat card.
- Every tiled correction overshoots the near planes at 30-56 px, whose tiles already hold something sharp:
  a tiled correction should change the map only where the rule predicts a failure. Not tried.
- Decided: all three tiled A's go to Phase 5; tiled B starts from the tile-aware A.
```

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
  training scenes untiled BokehNet blurs 17–27% too much (`scripts/reports/untiled_training_scenes.py`), so it
  isn't correct everywhere. Tiled and untiled each get their own curve, Correction A and Correction B.
