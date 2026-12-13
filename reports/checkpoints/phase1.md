# Checkpoint 1

## Results (numbers)

- Z pass is: **planar** (depth along the optical axis), so no conversion is needed.
  How we checked (Step 4, `blender/check_depth_pass.py`, Blender 5.2.5, job `depth-check`): depth
  of a flat wall facing the camera at exactly 3 m. All 1,048,576 pixels read 3.000 m, including
  the centre, the middle of the left edge and two corners (3.0000 m). Ray distance would give
  about 3.37 m in the corners.
- hand / tool / formula check on one disc (point board `points_00`, sphere at 0.5 m, focus
  1.5 m, f/1.8): **57 / 52.6 / 54.5 px**, with the formula as it was then.
  - The pixel values of the rendered image give 55 px counting any light and 53 px counting
    pixels with at least half the inside light, so the hand count was a few pixels high.
  - With the formula as it is now (see Decisions) the expected disc is 52.7 px, 52.7 combined
    with the sphere's own 2.5 px image.

- ruler, first look (Step 6): point board `points_00`, one config (focus 1.5 m, f/1.8), 38 discs,
  none failed. Median |error| **1.0%**, median error **-1.0%** (all discs expected >= 4 px).
  No texture patches and no other configs yet, so success criterion 1 is not decided.

  Pattern (written by Claude at the students' request; pixel values are read off the plot, so
  approximate):

  | expected (px) | error (%) | gap (px) |
  | --- | --- | --- |
  | 4 | +2 to -13 | +0.1 to -0.5 |
  | 9 | -6 to -8 | -0.5 to -0.7 |
  | 11 | -3 to -5 | -0.3 to -0.6 |
  | 20 | about -1.3 | about -0.25 |
  | 53 | about -0.2 | about -0.1 |

  - Mainly a **small offset**: the ruler reads under the formula by less than 1 px. The percent
    error shrinks as discs grow, so it is not a wrong scale (a slope would keep the percent
    constant). The gap is not exactly constant: it is larger for discs under about 12 px than
    for large ones. Cause not yet known.
  - **Noise** only at about 4 px, where readings go both ways (pixelization).
  - **Front and behind focus**: no clear difference, but there are few front-of-focus points.

- ruler, full run on `points_00` and `texture_00`, all six configs (768 measurements, none
  failed, no patch under confidence 0.5):

  | kind | expected | n | median abs. error | median error |
  | --- | --- | --- | --- | --- |
  | points | >= 4 px | 191 | **2.7%** | -2.7% |
  | points | < 4 px | 37 | 8.0% | +2.3% |
  | texture | >= 4 px | 396 | **0.1%** | -0.1% |
  | texture | < 4 px | 144 | 4.4% | -4.4% |

  Success criterion 1 (about 5% or less from 4 px up) is met on these two scenes. It is to be
  checked again on the full calibration set (Step 7).

  - By size, points: 4-8 px **7.4%** (above 5%), 8-16 px 3.3%, 16-32 px 0.8%, over 32 px 0.2%.
    The ruler reads short by 0.4-0.5 px on small discs and 0.1-0.2 px on large ones.
  - By size, texture: 4-8 px 0.8%, and 0.2% or less above that.
  - By config (>= 4 px): points 1.0% to 3.8%, texture 0.05% to 0.36%. The 4 m focus configs
    agree with K = f^2 / N as well as the 1.5 m ones.

## Figures (paths)

- `reports/figures/phase1_ruler.png` (full run on the two scenes)

## What surprised us

## Decisions we made

- Blur formula: **follow Blender** (option B), `K = f^2 / N`, instead of the textbook thin lens
  `K = f^2 * S1 / (N * (S1 - f))`. Measured discs were 3.4% under the textbook value, which is
  the factor S1/(S1 - f) at 1.5 m focus. This rests on one disc; Step 6 checks all of them and
  4 m focus. The alternative (A) was to render with a slightly wider aperture.
- Ruler: confidence = 1 - min/median of the error curve; texture energy = mean squared gradient;
  fitted gain limited to 0.5-2; disc plateau = median above the 50% level.

## Open questions for Claude

- Update the tutorial pages that give the textbook K (worked example: 41 px*m and 27 px become
  39.5 px*m and 26.3 px).
