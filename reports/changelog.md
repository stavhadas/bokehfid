# Changelog for Thursday, 24 December

*For project collaborators. Newest day first. Last update: Wednesday 23 December.*

## Where we stand

- **We now handle both modes,** tiled (the Genfocus default) and untiled, instead of choosing one.

  | | Tiled | Untiled |
  | --- | --- | --- |
  | Response curve | done: too little blur (about 1.7 px per unit of D up to 30) | done: too much (about 2.2 px per unit) |
  | Correction A | done: three versions on 4 scenes; none passes the rule; tile-aware A best at 13-30 px (6.58 → 2.85 px) and B's base | done: scene-curve A on 18 validation scenes, 30-56 px 10.9 → 3.75 px |
  | Correction B | second form (forward model) on the tile-aware A: meets the rule against it (13-30 px 2.96 → 1.65), but is worse than no correction at 2-13 and 30-56 px | first form: better offline, worse than A in the loop; second form: nothing to learn beyond the curve. Keeps A |

- **The two modes fail differently.** Tiled: the blur is right only if the same tile also holds something sharp.
  Untiled: about 1 px off on the calibration scenes, but 17 to 27% too much blur on the 120 training scenes.
- **Untiled B (first form) lost to the refitted A in the closed loop.** A second form, a forward model of BokehNet
  inverted at use time, is written and is first tested on the untiled data; the tiled data for it is being collected.
- **Corrections and the final test cover blur up to 56 px (D up to about 33).** Larger D moved to a new optional
  Phase 6.
- **Tiled, small blurs:** a 16 px sharp spot per tile makes a tile with nothing sharp blur as asked (anchor test).

Background: [paper.md](paper.md). Next jobs and their commands: [todo.md](todo.md).

## Wednesday, 23 December

### Result: the final test on the 8 held-out scenes, both modes (Phase 5)

- **Runs:** 8 scenes × 4 lenses × 2 seeds; untiled 4 methods (256 runs), tiled 5 methods (320 runs, tiled B added after Phase 4).
  About 16 GPU-hours in all. Details: [phase5.md](checkpoints/phase5.md), [table](phase5_table.md), paper Section 5.6.
- **Untiled:** the scene-curve A removes 61% of the blur error (2.28 → 0.89 px, interval −68 to −54%); B (first form) does not beat it.
- **Tiled:** the plain model is worse (3.54 px against 2.28). The three tile-rule A's improve it by 10-29% with intervals across 0
  (tile-aware A −10%: the 30% rule is not met). Tiled B is the only one clearly better than doing nothing: 2.25 px, −36% [−52, −16],
  and better than the tile-aware A in all 8 scenes. But on object pixels alone B is −6% (the gain is on the background photo, 63% of
  the patches).
- **Lights:** about one light in five becomes a disc in every method (GT 97%).
- **Fix to the table:** the "vs none" interval is now a bootstrap of the change of the means (before, the mean of per-scene
  percentages, which two scenes with small baselines pulled up); untiled values moved by 1-2 points.
- **Checkpoint 5 (Notion):** the Phase 5, 6 and 7 pages and the main-page changelog are updated: real run times (about 16 GPU-hours), the findings, the
  time of the locked test in Phase 6 (2-8 GPU-hours; untiled first), and how to frame the results in Phase 7.
- **For you:** read the drafts in phase5.md and the paper and correct them. Claude also drafted the one-sentence conclusion, the reflection answers and the
  exit checklist (phase5.md); change them if you see it differently.

## Tuesday, 22 December

### Phase 5 preparation (code and protocol draft; nothing opened, nothing run on a GPU)

- **Metrics:** `metrics.py` gives the blur-size error on a grid of patches under Phase 4's validity rules (so numbers compare with
  the validation loop), split by front/behind focus, near focus and the three bands of wanted blur; the highlight discs apart from
  it; and LPIPS, SSIM and PSNR, reported over the object pixels and over the whole image (decided: the HDRI background is shown both ways).
- **Evaluation:** `evaluation.py`, `evaluate.py`, `evaluate_once.py`, `summarize_phase5.py` and `jobs/eval_phase5.sh`: the plan
  (8 scenes × 4 lenses × 2 seeds × the methods of each mode), resumable runs, a reference row from Blender's GT, the table with a
  bootstrap interval over scenes, and the figures. The test folder opens only with `UNLOCK_TEST=True` and a committed,
  unchanged protocol. Tiled B is not wired in yet.
- **Protocol draft:** [phase5.md](checkpoints/phase5.md), with the students' answers of today (Phase 4 validity rules, background both
  ways, anchors in the anchor A only, the four lenses f{1.5, 4} m × N{1.8, 2.8}). Three items are still open.
- **Tests:** made-up scenes on a CPU. The LPIPS tests are skipped on the laptop (no torch there). The GPU scripts have not run.

### Result: tiled closed loop (23 December, Phase 4 Step 7, tiled)

- **The tiled B meets the rule against the tile-aware A** on the 36 validation runs: typical error 2.96 → 1.65 px at 13-30 px
  and 9.45 → 4.95 px at 30-56 px, bias no worse; at 2-13 px 2.97 → 1.27 px. B is better in about 90% of the runs.
- **But the plain map is better than B** at 2-13 px (1.04 against 1.27) and at 30-56 px (2.80 against 4.95); B wins only at
  13-30 px (1.65 against 2.48). The tile-aware A over-blurs on these scenes (bias +9.4 px at 30-56), so beating it is easy.
- **Overfit test passed** with 3000 epochs (0.10 / 0.03 / 0.39 px); the fail at 1000 epochs was too few epochs.
- **Students' reading:** this is a result in itself; not investigated further. The offline gain was mostly D and the tile, so
  B is largely a recalibration of the tile model, not use of image content.

### Result: the tiled forward model beats the tile model offline (23 December)

- **Validation, error of the predicted blur, network / tile model alone:** weighted 1.64 / 2.30 (-28%); at 13-30 px 2.10 / 3.21
  px. Untiled the same model was 3% better; tiled it is clearly better.
- **Mostly D and the tile, not the image:** with the image blanked the network is still at 1.73 (image: about 5%); a plain
  rescaling of the tile model gets 2.08. Part of the gain is likely what a refit of the tile model would also give.
- **Overfit test: rule not met** (1.43 and 1.32 px in two bands, still falling at 1000 epochs); rerun with 3000 epochs.
- **Pipeline** stopped before the loops produced anything; the loops are submitted by hand (todo.md).

### Tiled B: built on Phase 3's tile-aware A (code ready)

- **Decided (students):** the tiled B starts from the tile-aware A with the tile model fitted in Phase 3 (section 5.4 of the
  paper), no refit. That also settles the anchor question: no anchors, because the tile-aware A has none.
- **Built:** the tiled forward model now predicts blur from the tile model plus a learned correction, and its inversion
  starts from the tile-aware A, so an untrained network gives exactly that A. `closed_loop_val.py --tiled` runs the
  tile-aware A and the tiled B on the 36 validation runs; `analyze_b_loop.py --tiled` scores them under Step 7's rule
  (proposed, fixed before any result). `jobs/phase4_tiled_loop.sh`. The tile model is copied to
  `reports/response/tile_model.json`.
- **First look, one scene:** on the two tiled training runs on the laptop the tile model predicts about 1.4 px too little
  blur (the card curve about 1.5 px), better only at 13-30 px. One scene is weak evidence.
- **Next:** the collection finishes (about 8.5 h), then the tile-aware A on the validation scenes (the bar), the overfit
  test and training. Commands: [todo.md](todo.md), section 3.

### Result: Phase 3 finished; the tiled corrections (Step 7)

- **Anchor test:** with nine 16 px sharp windows, a flat brick card asking for D = 12 blurs everywhere (100% of patches,
  median 22.8 px against 21.8 from the curve); without them 89%, median 15.1 px. The anchor A uses 16 px.
- **Tile model:** held-out mean error 1.89 px on the 4 calibration scenes, against 3.35 for D alone and 4.48 without
  correction.
- **Tiled closed loop (72 runs), typical error at 2-13 / 13-30 / 30-56 px:** no correction 2.56 / 6.58 / 4.33; card-curve
  A 2.54 / 5.79 / 6.10; anchor A 1.58 / 3.19 / 10.27; tile-aware A 2.45 / 2.85 / 5.50. **None passes the rule:** all
  fail at 30-56 px, where the 4 nearest planes already blurred about right and every correction overshoots them. Anchors
  and the tile model remove the planes that stayed sharp. Anchors cost 0.2 dB PSNR around the windows.
- **Decided (students):** all three tiled A's are reported; **tiled B starts from the tile-aware A** (its code changes
  later, in Phase 4). A mix of the three by blur size was discussed and not taken.
- The paper is rewritten as a finished paper (Phases 1-4), with these results.
- **Checkpoint 3 (final) run on the tutorial:** Phase 4 now names the tile-aware A as tiled B's base, with its numbers to
  beat; Phase 5 lists the methods per mode (untiled 4, tiled 5), adds the anchor cost and the per-band breakdown, and
  budgets about 15 GPU-hours; Phase 6 warns that the scene curve and the tile model have no data at large D; Phase 7
  starts from the paper draft.

### Untiled Phase 4 finished

- `phase4.md` has the filled Checkpoint 4 report for untiled: runtime 60 s per run (tiled about 125 s), both forms of
  B, and where the checkpoints are. Left for the students: the reflection questions and the reading of r − g(D).

### Result: untiled, the forward model finds nothing to learn beyond the curve

- **Overfit test passed** (0.1 px of error). **Trained, it predicts the measured blur barely better than g:** weighted error
  1.63 against 1.68, plain 3.43 against 3.44 px; best epoch 5. Inverted, it moves A's map by under 1%.
- **Reading:** without tiles, the image adds almost nothing to the blur once D is known; the rest looks like seed noise.
  The first B's offline gain was most likely regression shrinkage. **Decided:** no untiled loop for it; untiled keeps the
  refitted A. The forward model goes on to tiled, whose 240 runs are being collected (pilot: about as many valid patches
  as untiled, about 8.5 hours in all).

### Correction B, second form: a forward model, inverted at use time

- **Why.** The first B learned "which D produced this measured blur". Measured blur is noisy, so that answer shrinks
  towards the middle, and in the loop (clean wanted blur) it asked for 1-1.6 D too little. The second form learns the
  direction BokehNet goes, the blur for a given map and image, r = g(D) + δ, and finds the map by inverting it. It only adds
  a smooth correction to A's map, so depth edges stay sharp. An untrained network gives exactly A.
- **Decided (students):** loss relative above 16 px; B moves A's map by at most 25% of A's D (at least 1 unit); tiled data is
  240 runs (cameras 0 and 1, about 11 GPU-hours) in `data/collect_tiled`, collected now, in parallel with the untiled test.
- **Rules fixed before any result:** the untiled closed loop uses Step 7's rule against the refitted A. Proposed, to confirm:
  the overfit test passes under 1 px of error of r in each band.
- **New code:** `src/bokehfid/forward_net.py`, `correct_B_forward`, `train_correction.py --kind forward`,
  `collect_train.py --tiled`, method `B_fwd` in `closed_loop_val.py`, `analyze_b_loop.py --b-method B_fwd`,
  `jobs/phase4_forward_loop.sh`. Commands: [todo.md](todo.md), section 3.

### Paper updated

- [paper.md](paper.md) now covers everything up to today: the scene-curve A on the validation scenes, the anchor test
  (16 px), the tile model, the first scene of the tiled loop (preliminary), and Correction B (overfit test passed,
  trained, better offline, not better in the loop). New figures: `phase3_anchor_test.png`, `phase3_tile_model.png`.

### Result: B does not beat the refitted A in the closed loop (Phase 4 Step 7, untiled)

- **36 validation runs, typical error in px, refitted A / B:** 2-13 px 0.76 / 0.98; 13-30 px 1.69 / 1.97; 30-56 px 3.75 / 5.32.
  The rule fixed beforehand is not met (13-30 px: error not smaller and bias worse by 1.35 px; 30-56 px: error not smaller).
  B wins in 9 of 21, 7 of 24 and 10 of 23 runs. B still beats no correction and the card-curve A at 13-56 px.
- **The offline win (error of D -18%) did not carry over.** B's bias turns more negative as the blur grows (-0.91 px at
  13-30, -3.78 px at 56+). With the clean wanted blur as input, as in the loop, B asks for 1.0 D too little at D = 16-24 and
  1.6 D too little at D = 24-34 (A is within 0.1). Consistent with the training/test mismatch of Step 1, not proven.
- **Outside the valid patches** B moves the map away from A by more than 1 on 30% of the area; the loop cannot judge that.
- **Decided (students, 22 December): accept this result.** The final test carries the refitted A for untiled. B is reported as
  "content awareness did not help in this form" (it does not beat A in the closed loop), with the numbers above. No
  second attempt before Thursday.

### Step 7 (untiled) was set up before this result (Phase 4)

- **Design, fixed before any result:** the 36 validation runs of Phase 3, with none and A reused and only B rendered (about
  45 min of GPU). B passes if, against the refitted A, its typical error is smaller at 13-30 and 30-56 px, its |bias| is no
  worse by more than 0.3 px, and it is no more than 0.3 px worse at 2-13 px. The physical lenses wait for Phase 5.
- **Code:** `correct_B` in `correction.py`; method B in `scripts/closed_loop_val.py` (the name in the Notion prompt was
  already Phase 3's); `jobs/phase4_closed_loop.sh`; `scripts/analyze_b_loop.py`. 688 tests pass (one tiled-analysis test needs
  `skimage`, missing in the laptop env).
- **A look before any job:** B's map is a smoothed version of A's, because it sees the wanted blur only on the 31 x 31 patch
  grid. Inside the valid patches it differs little from A, but elsewhere it moves D by more than 1 on 20 to 43% of the map in
  the two runs we looked at. The loop scores only valid patches, so it cannot judge this; the script prints the number.

### Result: untiled B is trained and beats A offline (Phase 4 Step 6)

- **λ = 0**, by the rule fixed beforehand (lowest weighted error on the validation scenes). The three λ differ by about
  2% (0.728, 0.744, 0.741, one seed each), so the TV term makes no real difference.
- **Validation error of D (36 runs), A / B:** weighted 0.855 / 0.728; plain 1.47 / 1.20 (D 0–8: 0.83 / 0.73; D 8–33:
  2.12 / 1.69). B is better in both ranges, by about 18%. The mean square error falls from 5.70 to 3.41.
- **Training equals validation** (0.741 and 0.745 at epoch 100), so there is no overfitting; the error stops falling after epoch 60–80.
- **B partly learns the scene-to-scene excess of blur:** where A is far off for a whole run, B moves D the other way.
  Whether what it adds is structure or noise is left open until after Phase 5 (students' decision); λ = 0 is confirmed.
- This is offline. The closed loop on the validation scenes decides (Step 7): B has to beat the refit A's 0.69 / 1.69 / 3.75 px.
- Figures: `phase4_train_curves.png`, `phase4_val_samples.png`.

### Result: B's memorising test passes (Phase 4 Step 5)

- **Cause of the two failures:** B's correction started small and noisy (`scale` 0.1, random last layer), so it
  learned far too slowly. Now it starts equal to A (last layer zero, `scale` 1). The commit is `a99fa5c`.
- **The test needs 1000 epochs at lr 0.003** on full-size images. With 300 epochs at lr 0.001 it reached 1.03, and with
  1000 epochs at lr 0.001 it still left 1.03 in the range D = 0–8.
- **Result, 4 runs, error of D (A = 1.93):** λ = 0: 0.055 (D 0–8: 0.058, D 8–33: 0.055); λ = 0.1: 0.055 (0.066, 0.054).
  98.4% of the pixels are within 0.5, and the maps show whole patches corrected, not dots.
  Figures: `phase4_overfit_passed.png`, `phase4_overfit_maps.png`.
- **The real trainings keep lr 0.001** (students' decision). One job per λ in {0, 0.01, 0.1}.
- **Code now follows the D ≤ 33 decision:** B reports the ranges 0–8 and 8–33, reads only cameras 0–1, and camera 2
  (collect-c) writes into `data/collect_large`. B's default curve is the refit untiled A.
- **Cluster jobs:** a job slowed to 11 s per epoch while another job shared the node (cause not settled). With
  `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4` it runs at 0.16 s per epoch. Every job command now sets them.

### Result: the scene-curve A passes on the validation scenes (Phase 3 Step 6)

- The 36-run validation loop (untiled) is scored. Typical error in px (bias), none / card-curve A / scene-curve A:
  2-13 px 1.24 / 0.79 / 0.69; 13-30 px 3.62 / 2.24 / 1.69 (bias +0.44); 30-56 px 10.90 / 7.39 / 3.75 (bias +0.50).
- It passes all three parts of the rule fixed beforehand, so it is the untiled A for Phases 4 and 5. The earlier
  prediction (1.92 and 5.31 px) was cautious. The 3.75 px left at 30-56 px is what B has to beat.
- Figure: `reports/figures/phase3_val_loop.png`. Notion Phase 3 Step 6 is marked done.

### Decisions

- **Untiled Correction A gets refitted on the training scenes** (Phase 3 Step 6). The fit uses only the train split.
  The validation scenes check it in a closed loop.
- **The success rule, fixed before any result:** the scene-curve A must beat the card-curve A at 13–30 and 30–56 px of wanted blur,
  with its bias closer to zero, and be no more than 0.3 px worse at 2–13 px.
- **Weighting for the untiled refit: 1a**, every patch counts equally, each bin of D reduced to its median. It was the
  only option without bias in the trial fit.
- **Tiled: build both corrections instead of choosing one.** The final benchmark, tiled, compares no correction,
  Correction A, the tile-aware A, A with anchors (a small sharp spot in each tile's map), and Correction B. The
  anchor test now sets the size of the spot.
- **Collect more data wherever we can.** collect-c (120 untiled runs at D 33–100) was sent. It serves the refit above
  D = 33, and Correction B. ***Changed later the same day,*** see the next point.
- **Corrections and the final test stay in the realistic range: blur up to 56 px, D up to about 33.** Our lenses
  never ask for more, the top of both curves is uncertain (untiled has no valid reading at D = 100, so it ends at 80),
  and at large D the ruler itself goes wrong near depth edges. The response curves keep their full range, 0 to 100.
  - The untiled refit of A and Correction B use only cameras 0–1 (collect-a and collect-b, 240 runs).
  - collect-c is kept apart, in `data/collect_large`, for a **new optional Phase 6, Large D**. That phase trains and
    tests above 33, re-rendering the same 8 locked test scenes with stronger lenses (100–250 px of blur).
  - The report is now Phase 7.
  - Two open decisions in the todo are gone: how to join the curve above the data, and whether to judge the
    56+ px band. Neither matters below 33.

### Results

- **A trial fit found a problem with our weighting choice** (cameras 0–1, checked on the train split only). Giving
  each run one vote per range of D makes the curve ask for too much blur at small D: typical error at 2–13 px 2.27 px,
  against 1.38 for the card-curve A. Counting every patch equally removes that bias (1.22 px). In this estimate, though, no
  version beats the card-curve A at 13–30 px. The weighting is open again: see [todo.md](todo.md).
- **The final untiled refit (1a) is fitted.** Scored on the validation runs' uncorrected outputs (not yet a closed
  loop), typical error at 2–13 / 13–30 / 30–56 px: scene-curve A 1.13 / 1.92 / 5.31 px, the card-curve A 1.33 / 2.42 / 8.38 px. On
  paper that passes the success rule; the closed loop on the validation scenes (72 runs) is the real test.

### Built

- **Step 7 code, tiled (nothing run on the cluster yet):** the anchor A and the tile-aware A, with their tests
  (`src/bokehfid/tiles.py`, `correction.py`), the anchor test, the tile-model fit, the tiled part of the closed loop,
  the tiled tables of the analysis, and `jobs/phase3_tiled.sh`. The tile-aware solve had to be rebuilt once: the first
  version oscillated, because a pixel with a big D looked like it sat in a "sharp" tile. It now settles in about 5 rounds.
  The old tile analysis' "1.2 px" turned out to be unstable (1.1 to 1.4 px, from rounding); the mean, 2.1 px, is stable.
- `src/bokehfid/refit.py`, `scripts/refit_untiled_A.py`, `scripts/closed_loop_val.py` with `jobs/phase3_refit.sh`,
  `scripts/analyze_val_loop.py`, and tests (including collect → loop → score with a fake BokehNet). The camera and
  the blur measurement moved into `correction_data.py`, so the collection and the loop use the same code.
- **The Notion tutorial now follows the range decision.** There is a new page, Phase 6 Large D (optional), and the
  report is Phase 7. Phases 3–5 say "up to 56 px / D ≈ 33", and Phase 4 no longer says B covers 0–100. Every page
  has a status line at the top.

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
  | 13–30 px | 1.03 | 1.17 | 3.7 px |
  | 30–56 px | 1.08 | 1.23 | 9.2 px |

  ![Untiled BokehNet on the training scenes](figures/untiled_training_scenes.png)

  Measured again with trial blurs up to 340 px (instead of 140), the numbers hardly changed.

  A new curve fitted on these scenes lowers the typical error at 30–56 px from 9.2 to 4.7 px, on scenes it has not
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

- The Notion tutorial is up to date (22 December): finished steps have a ✅, and Phases 3 to 6 now plan for both
  modes, with new steps for the untiled refit and the tiled correction.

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
- ~~Which two stronger virtual lenses should test the corrections at large blur?~~ Moved to the optional Phase 6
  (22 December).
- ~~Should the final test include a stronger lens too?~~ Decided 22 December: no. Phase 5 uses the realistic lenses,
  and Phase 6 re-renders the test scenes with stronger ones.
