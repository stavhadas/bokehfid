# Changelog for Thursday, 24 December

*For project collaborators. Newest day first. Last update: Sunday 20 December, afternoon.*

## Where we stand

- **We now handle both modes,** tiled (the Genfocus default) and untiled, instead of choosing one.

  | | Tiled | Untiled |
  | --- | --- | --- |
  | Response curve | done: too little blur (about 1.7 px per unit of D up to 30) | done: too much (about 2.2 px per unit) |
  | Correction A | tried on one scene: mean error 9.2 → 7.2 px | tried on 4 scenes: 1.49 → 1.22 px |
  | Correction B | no data yet, not trained | 240 runs collected, not trained |

- **The two modes fail differently.** Tiled: the blur is right only if the same tile also holds something sharp.
  Untiled: about 1 px off on the calibration scenes, but 16 to 27% too much blur on the 120 training scenes.
- **B is blocked in both modes** until it passes its memorising test.
- **Not known yet:** how to get less than 20 px of blur in a tile with nothing sharp. Next idea: add a small sharp spot
  to the map.

Background: [paper.md](paper.md). Next jobs and their commands: [todo.md](todo.md).

## Sunday, 20 December

### Results

- **Correction A with tiles helped only a little.** On one realistic scene, the mean blur error fell from
  9.2 to 7.2 px.
- **Removing the tiles helped more than A did.** Same scene, no correction: 3.0 px. This is one scene, one lens
  and one seed.
- **The full test on all 4 calibration scenes confirms it** (6 lens settings each, one seed, 96 measured
  planes):

  | | Typical (median) error | Mean error | Bias |
  | --- | --- | --- | --- |
  | Tiled, no correction (Genfocus default) | 2.61 px | 4.48 px | −3.24 px |
  | Untiled, no correction | 0.99 px | 1.49 px | +0.73 px |
  | Untiled, Correction A | 0.99 px | 1.22 px | −0.16 px |

  A helps mainly at larger blurs (above 30 px: 3.3 → 2.3 px). Below 13 px it changes almost nothing. Our rule for success was a smaller median
  error *and* a bias closer to zero. The bias passes. The median is a tie: 0.9899 px against
  0.9901 px.
- **Point lights still fail without tiles.** Only 9 to 11 of 38 could be measured, and those were 12 to 18 px off.
- **We have the untiled response curve.** D is the blur value we ask for (0 to 100), and a perfect model
  would draw 2 px of blur per unit of D. Measured on flat textures:
  - Up to D = 30 BokehNet draws about 2.2 px per unit, a little too much. With tiles it was about 1.7, too little.
  - From D = 50 to 80 it draws about 2.6 px per unit, and readings scatter much more.
  - At D = 100 no reading was reliable, so the curve ends at D = 80 (209 px).

  ![Untiled and tiled response curves](figures/phase3_untiled_curve.png)

  - The dead zone has almost disappeared: half of the regions blur at D ≈ 1.2, against 4.3 with tiles.
- **Training scenes blur more than the curve predicts,** by about 2 to 9 px (4 runs on 2 scenes). The amount
  differs between scenes. If this holds on more scenes, it is something B could learn and A cannot.
- **Wide blurs near object edges gave wrong readings.** Our ruler assumes one blur size, but there two depths
  mix. We now leave those patches out, which costs about a third of them.
- **The memorising test failed twice.**
  1. The network corrected only dots at the patch centres, because the loss looked only there. The loss now
     covers whole areas.
  2. With that fixed, the error of D fell only from 8.8 to 6.9 in 300 steps. It should get close to 0. We
     don't know the cause yet.

- **What goes wrong with tiles** (existing runs, no new ones). Of the planes that want more than 5 px:

  | What the tile holds | Planes | Share of the wanted blur drawn |
  | --- | --- | --- |
  | something nearly sharp | 15 | 105% |
  | in between | 28 | 75% |
  | nothing sharp | 25 | 22% |

  ![Blur by tile content](figures/tiled_rule.png)

  One curve (Correction A as it is) could lower the mean error from 4.5 to about 3.4 px at best. A version
  that also knows the lowest blur in each tile could reach about 2.1 px. These are predictions.
  Details: [tiled_correction_analysis.md](experiments/tiled_correction_analysis.md).

- **Untiled is clearly less accurate on the training scenes** (collect-a and collect-b: 240 runs, 120 scenes, only
  patches that pass our validity rule, one value per run):

  | Wanted blur | Measured ÷ wanted, 4 calibration scenes | Measured ÷ wanted, training scenes | Typical error, training scenes |
  | --- | --- | --- | --- |
  | 2–13 px | 1.00 | 1.27 | 1.8 px |
  | 13–30 px | 1.03 | 1.16 | 3.5 px |
  | 30–56 px | 1.08 | 1.24 | 9.3 px |

  ![Untiled BokehNet on the training scenes](figures/untiled_training_scenes.png)

  A new curve fitted on these scenes lowers the typical error at 30–56 px from 9.3 to 4.5 px, on scenes it has not
  seen. The rest differs from scene to scene, so one curve can't remove it. These are predictions, not new runs.

- **Tiled gap runs (8 runs): large blurs work, small ones don't.** We asked for one D everywhere, so nothing in any
  tile was sharp. From D = 15 up we get a reliable 20 px or more. At D = 12, parts of the image stay sharp while
  others blur by 15 to 18 px. 20 of our 25 planes in such tiles want less than 20 px, so a correction that only
  knows the tiles can fix less than we hoped.

  ![Tiled gap runs](figures/tiled_gap.png)

### Decisions

| Decision | Why |
| --- | --- |
| Run everything untiled (*reversed later the same day*) | with tiles, blur is not a function of D alone |
| Untiled BokehNet counts as correct: no correction (*reversed later the same day*) | about 1 px median error, up to 56 px of blur |
| Corrections A and B target only the tiled mode (*reversed later the same day*) | it is the Genfocus default, and it is where the error is |
| **Handle both modes, each with its own curve, A and B** | untiled also has a clear error on the training scenes |
| B learns the whole range, D = 0 to 100 (first plan: up to 33) | nobody has tested A above 33 |
| One more camera per scene for large D: 120 extra runs | the first 240 runs stop at D = 33 |
| Above D = 8, the loss counts relative errors | otherwise large D would dominate training |

### Built

- 120 random Blender scenes for training, all rendered.
- The scripts that collect the training data, and the network with its training script.
- A recap paper of the whole project so far, with 37 figures. Its results are sorted by stage (response curve,
  Correction A, Correction B, final test), and in each stage by tiled and untiled.

### Jobs

| Job | State on Sunday |
| --- | --- |
| collect-a and collect-b (240 untiled runs, D up to 33) | finished and analysed (see Results) |
| Tiled gap runs (8 runs, D = 12 to 22) | finished (see Results) |
| Untiled response curve and Correction A on all calibration scenes | finished |
| collect-c (120 runs, D = 33 to 100) | on hold: planned for untiled |
| Training B | blocked by the memorising test. Tiled B also needs its own data |

## To decide together on Thursday

- Is a correction of the tiled mode worth it, if running untiled gives a smaller error and is faster?
- Which two stronger virtual lenses should test the corrections at large blur?
- Should the final test include a stronger lens too? With our current lenses it never goes above D ≈ 25.
