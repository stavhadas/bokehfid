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

## Figures (paths)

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
