# Can Correction A or B fix tiled BokehNet?

**Status: analysis of existing runs, 2026-12-20. No new BokehNet runs, so every "could" below is a
prediction.** Script: `scripts/reports/tiled_correction_analysis.py`.

## Summary

- **The blur in tiled mode follows a rule:** it depends on the requested D and on the lowest D in the
  same tile. If a tile holds something nearly in focus, the blur is right. If nothing in it is sharp, most of
  the blur is missing.
- **Correction A as it is (one curve) can fix only a small part.** The same D gives different blur in different tiles.
- **A tile-aware A could fix about half of the mean error.** It uses two numbers: the wanted blur, and the
  lowest wanted blur in the tile.
- **B could learn the same rule,** but needs about 11 GPU-hours of new, tiled training data, and an input
  that tells it where the tiles are.

## 1. The rule

![Blur by tile content](../figures/tiled_rule.png)

Measured blur as a share of 2D, for patches with D ≥ 5:

| Lowest D in the tile / own D | Closed loop (4 scenes) | Probe maps (Phase 2) |
| --- | --- | --- |
| up to 0.1 | 1.02 | 0.98 |
| 0.1–0.3 | 0.95 | 0.87 |
| 0.3–0.5 | 0.85 | 0.75 |
| 0.5–0.7 | 0.68 | 0.49 (3 cells) |
| 0.7–0.9 | 0.64 | 0.55 (3 cells) |
| 0.9–1.1 (nothing sharper) | **0.19** | **0.33** |

Two separate datasets agree. This is the guess from Phase 3 ("the lowest D in a tile counts as in focus"),
now seen on 4 scenes and on the probe maps.

## 2. How much error could each correction remove?

We predict the blur of each scene from the other three scenes and the probe maps. What the prediction
misses is an estimate of the error that a correction with the same information would leave.

| Information used | Median error | Mean error |
| --- | --- | --- |
| none (no correction) | 2.6 px | 4.5 px |
| D alone: the best case for A | 2.6 px | 3.4 px |
| D and the lowest D in the tile | 1.1 px | 2.1 px |
| *for comparison: simply running untiled* | *1.0 px* | *1.5 px* |

The median for the tile-aware row is not stable to the second digit: with 68 planes and a boosted-tree model it moved
between 1.1 and 1.4 px when the tile minima changed by 1e-15 (rounding). The script now rounds them (9 decimals) and
gives 1.1. The mean, 2.1 px, did not move.

## 3. What is still uncertain

- **Can a tile without anything sharp be made to blur by 12 to 50 px?** With one D everywhere, D = 10 gives 2–10 px
  and D = 30 gives 53–60 px. Nothing was measured in between. If the blur jumps there, no correction can
  reach the sizes between, and backgrounds in our scenes want up to 26 px.
- **Changing the map changes the rule's input.** Raising D in a whole tile also raises its lowest D. A
  correction must solve for the tile as a whole, and tiles overlap.
- **Predicting is not correcting.** Only a closed loop shows whether it works.
- The outlines of the planes are approximated by rectangles. All closed-loop runs use one seed.

## 4. Suggested steps

1. **Fill the gap** (about 25 GPU-minutes): constant maps, tiled, D = 12, 15, 18 and 22 on 2 textures (8 runs).
   This decides whether the idea can work at all.
2. **If the blur rises gradually:** build the tile-aware A and run it on the 4 calibration scenes (24 runs,
   about 1.1 GPU-hours).
3. **Only then decide on B.** It has to beat the tile-aware A. It needs tiled data: 240 runs at about 170 s
   are 11 GPU-hours. The untiled runs of collect-a and collect-b can't be used for it.
4. **If the blur jumps:** no map can give the sizes in between. The result is then the rule itself, and
   the advice to run untiled.

## 5. Result of the gap runs (20 December)

Step 1 above is done: 8 runs, tiled, seed 0 (`python scripts/reports/tiled_gap_figure.py`).

![Gap runs](../figures/tiled_gap.png)

- **D = 15 to 22 works:** 80–95% of the perfect blur, and regions of one run are within 7–27% of each other.
- **D = 12 does not:** one image holds sharp regions (2–3 px) and blurred ones (15–18 px), on both textures. This is the
  bad case we wrote down before we saw these runs.
- **This range matters.** 25 planes of the closed loop lie in tiles with nothing sharp. 20 of them want less than 20 px,
  where no single D is reliable. So the predicted 2.1 px (section 2) is probably too optimistic.
- **New idea, not tested: an anchor.** Where a tile holds something sharp, planes get about 105% of the wanted blur.
  A small spot of D = 0 in each tile might therefore fix the rest of it. The price is a small sharp spot, so the
  question is how small it can be.
