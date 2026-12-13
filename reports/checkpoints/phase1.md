# Checkpoint 1

**Status: complete.**

## Results

- **Z pass is: planar** (depth along the optical axis), so no conversion is needed.
  How we checked (Step 4, `blender/check_depth_pass.py`, Blender 5.2.5, job `depth-check`): depth
  of a flat wall facing the camera at exactly 3 m. All 1,048,576 pixels read 3.000 m, including
  the centre, the middle of the left edge and two corners. Ray distance would give about 3.37 m
  in the corners.

- **ruler, median relative error** (full calibration set, 3 point boards and 4 texture scenes,
  all six configs, 3768 measurements, none failed, no patch under confidence 0.5):

  | kind | expected | n | median abs. error | median error |
  | --- | --- | --- | --- | --- |
  | points | >= 4 px | 529 | **2.9%** | -2.8% |
  | points | < 4 px | 107 | 7.1% | -1.2% |
  | texture | >= 4 px | 2232 | **0.1%** | -0.1% |
  | texture | < 4 px | 900 | 100% | -100% |

  **Success criterion 1 (about 5% or less from 4 px up) is met.**

  - The 100% for texture under 4 px comes from where the planes are, not from a change in the
    ruler: 432 of those 900 patches expect less than 1 px (planes almost exactly at the focus
    distance). A disc under a pixel cannot be told from sharp, so relative error means nothing
    there. The plot confirms it: every reading beyond 50% error (471 of them) expects about
    1.4 px or less and reads about 0, so the miss is at most about 1.4 px.

  Systematic trend (full set):
  - The ruler reads **short by a small offset**, not by a wrong scale: the median gap shrinks in
    percent as blur grows. Cause not known.

    | expected (px) | points: median abs. error, gap | texture: median abs. error, gap |
    | --- | --- | --- |
    | 4-8 | **7.0%**, -0.43 px | 0.43%, -0.02 px |
    | 8-16 | 3.3%, -0.37 px | 0.15%, -0.02 px |
    | 16-32 | 0.9%, -0.20 px | 0.09%, -0.01 px |
    | over 32 | 0.2%, -0.11 px | 0.05%, -0.01 px |

    Points of 4-8 px are the one band above 5%.
  - Below 4 px: all 432 patches that expect under 1 px read exactly 0, and no reading under 4 px
    is off by more than 1.3 px.
  - Front vs behind focus (>= 4 px): points 1.4% in front and 3.8% behind, gaps -0.23 and
    -0.35 px; texture 0.09% and 0.17%. The gaps are all under half a pixel.
  - By scene (>= 4 px): points 2.7-3.0%, texture 0.10-0.15%. By config: points 1.2-4.8%,
    texture at most 0.21%.

- **hand / tool / formula check on one disc: 57 / 52.6 / 52.7 px** (`points_00`, sphere at
  0.5 m, focus 1.5 m, f/1.8). The formula gave 54.5 px before we changed it (see Decisions). The
  pixel values give 55 px counting any light and 53 px counting pixels with at least half the
  inside light, so the hand count was a few pixels high.

- **calib scenes: 3 points + 4 texture; test scenes: 8** (all rendered; **rendered OK: yes**, checked
  once by us). Test-lock record: AIF previews of all 8 were checked for composition, and
  `aif` and `gt_f1.5_N1.8` of `workshop_bench` were copied once to check the render, and one
  grid image per test scene was looked at once after the full render. **Locked from here until
  Phase 5.**

- **render time per scene** (depth, AIF and 6 renders, including loading, one A100):

  | kind | samples | seconds per scene |
  | --- | --- | --- |
  | texture | 512 | 21-23 |
  | points | 16384 | 206-208 |
  | test | 2048 | 117-222 |

- **radius vs diameter after BokehMe: radius** (rendered diameter about 2 x D). Source: BokehMe's
  renderer code (commit 8b3ed55, see `phase0.md`), which uses the value as a disc radius. Not
  certain: it does not show how Genfocus built its training maps. Phase 2 tests it.

## Figures (paths)

- `reports/figures/phase1_ruler.png` (full calibration set)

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
