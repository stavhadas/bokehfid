# Changelog for Thursday, 24 December

*For project collaborators. Newest day first. Last update: Sunday 20 December, afternoon.*

## Where we stand

- **The project now runs BokehNet without tiles.** With tiles, the blur of a region also depends on what else
  falls in its tile, so no correction of the map can work reliably.
- **Data is being collected** for Correction B, the small network that looks at the image.
- **Blocking:** the network does not yet pass its first basic test (memorising 4 runs). Training waits for a fix.
- **Untiled BokehNet is already close to a real lens** on our calibration scenes: typically 1 px off. Correction A
  removes most of the remaining bias, but the typical error stays about 1 px.
- **Not known yet:** whether B beats A, and how either does at blurs above 56 px.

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

### Decisions

| Decision | Why |
| --- | --- |
| Run everything untiled from now on | with tiles, blur is not a function of D alone |
| B learns the whole range, D = 0 to 100 (first plan: up to 33) | nobody has tested A above 33 |
| One more camera per scene for large D: 120 extra runs | the first 240 runs stop at D = 33 |
| Above D = 8, the loss counts relative errors | otherwise large D would dominate training |

### Built

- 120 random Blender scenes for training, all rendered.
- The scripts that collect the training data, and the network with its training script.
- A recap paper of the whole project so far, with 32 figures.

### Jobs

| Job | State on Sunday |
| --- | --- |
| collect-a and collect-b (240 runs, D up to 33) | running |
| Untiled response curve and Correction A on all calibration scenes | finished |
| collect-c (120 runs, D = 33 to 100) | waits for collect-a and collect-b |
| Training B | waits for the memorising test, the untiled curve and all 360 runs |

## To decide together on Thursday

- Should B stop at D = 80 instead of 100? Above 80 we have no reliable reading, even in large boxes. This must
  be settled before collect-c starts, so it may be decided earlier.
- Which two stronger virtual lenses should test the corrections at large blur?
- Should the final test include a stronger lens too? With our current lenses it never goes above D ≈ 25.
