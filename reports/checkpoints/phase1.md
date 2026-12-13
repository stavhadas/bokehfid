# Checkpoint 1

**Status: partial.** The full render (Phase 1 Step 7) has not run yet. Items marked PENDING are
filled after it.

## Results

- **Z pass is: planar** (depth along the optical axis), so no conversion is needed.
  How we checked (Step 4, `blender/check_depth_pass.py`, Blender 5.2.5, job `depth-check`): depth
  of a flat wall facing the camera at exactly 3 m. All 1,048,576 pixels read 3.000 m, including
  the centre, the middle of the left edge and two corners. Ray distance would give about 3.37 m
  in the corners.

- **ruler, median relative error** (`points_00` and `texture_00`, all six configs, 768
  measurements, none failed, no patch under confidence 0.5):

  | kind | expected | n | median abs. error | median error |
  | --- | --- | --- | --- | --- |
  | points | >= 4 px | 191 | **2.7%** | -2.7% |
  | points | < 4 px | 37 | 8.0% | +2.3% |
  | texture | >= 4 px | 396 | **0.1%** | -0.1% |
  | texture | < 4 px | 144 | 4.4% | -4.4% |

  Success criterion 1 (about 5% or less from 4 px up) is met on these two scenes.
  PENDING: the same table on the full calibration set (7 scenes).

  Systematic trend:
  - The ruler reads **short by a small offset**, not by a wrong scale: 0.4-0.5 px on small discs
    and 0.1-0.2 px on large ones, so the percent error shrinks as blur grows. Cause not known.
  - By size, points: 4-8 px **7.4%** (above 5%), 8-16 px 3.3%, 16-32 px 0.8%, over 32 px 0.2%.
  - By size, texture: 4-8 px 0.8%, and 0.2% or less above that. Under about 2 px the patches read
    about 15% short, and some read 0.
  - Front and behind focus: no clear difference.
  - By config (>= 4 px): points 1.0% to 3.8%, texture 0.05% to 0.36%. Both focus distances agree
    with K = f^2 / N.

- **hand / tool / formula check on one disc: 57 / 52.6 / 52.7 px** (`points_00`, sphere at
  0.5 m, focus 1.5 m, f/1.8). The formula gave 54.5 px before we changed it (see Decisions). The
  pixel values give 55 px counting any light and 53 px counting pixels with at least half the
  inside light, so the hand count was a few pixels high.

- **calib scenes: 1 points + 1 texture rendered so far** (planned 3 + 4).
  **Test scenes: 0 of 8 rendered** (PENDING). Low-sample AIF previews of all 8 were checked for
  composition.

- **render time per scene** (7 images): PENDING, logged by `jobs/render_phase1.sh` to
  `runs/phase1/render_times.csv`. Samples differ by kind: texture 512, points 16384, test 2048.

- **radius vs diameter after BokehMe: radius** (rendered diameter about 2 x D). Source: BokehMe's
  renderer code (commit 8b3ed55, see `phase0.md`), which uses the value as a disc radius. Not
  certain: it does not show how Genfocus built its training maps. Phase 2 tests it.

## Figures (paths)

- `reports/figures/phase1_ruler.png` (two calibration scenes; PENDING the full set)

## Surprises

- Blender's camera does not follow the textbook thin lens: its blur is K = f^2 / N, without the
  factor S1 / (S1 - f).
- Many Poly Haven model files carry hidden helpers (rig handles with text labels, a stash
  sphere, lamp helpers, lower levels of detail). Appending the objects makes them visible, so
  they are switched off by name (`recipes.is_helper`).
- Under the radius hypothesis, D above about 45 gives discs larger than the 100 px window the
  ruler uses on point boards.

## Decisions we made

- Blur formula: **follow Blender** (option B), `K = f^2 / N`. The alternative (A) was to render
  with a slightly wider aperture.
- Ruler: confidence = 1 - min/median of the error curve; texture energy = mean squared gradient;
  fitted gain limited to 0.5-2; disc plateau = median above the 50% level. Texture patches need
  confidence >= 0.5.
- Test scenes: 2048 samples, lights about 5 px wide in the sharp image, 3-6 lights per scene in
  all three depth bands, 8k HDRIs. Composition is fixed from previews before the final render;
  no model or method is involved.

## Open questions for Claude

- Phase 2: which levels can the Voronoi point boards carry, given the window above?
- Known limit: the 0.01 px pixel filter makes edges in the realistic AIFs somewhat jagged.
