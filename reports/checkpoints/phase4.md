# Checkpoint 4

> **Scope, 2026-12-20:** Correction B is now planned for **both** modes, tiled and untiled. Everything below is the untiled
> plan. Its 240 runs are collected. The tiled plan waits for the gap runs:
> [tiled_correction_analysis.md](../experiments/tiled_correction_analysis.md).

> **Range, 2026-12-22:** B trains and is judged on D ≤ 33 only (cameras 0–1). Larger D is the optional Phase 6.

**Status (2026-12-23): finished (Checkpoint 4 run).** Untiled: neither form of B beats the refitted A, so untiled Phase 5 uses the refitted A and B is a negative result. Tiled: B (a forward model on the tile-aware A, no refit) meets the Step 7 rule against the tile-aware A, but the plain map is better at 2-13 and 30-56 px (students: a result in itself). "Structure or noise" for B's addition: Claude's draft answer (noise, for B's purposes) is in the Results table. The reading of r - g(D) and the reflection questions are Claude's drafts for the students to check.

| Step | Status |
| --- | --- |
| 1. Learning setup | done: drafted by Claude, confirmed by the students |
| 2. Training scenes | code done, 6 trial scenes approved, all 120 rendered |
| 3. Collect data | done: collect-a and collect-b (cameras 0 and 1, D up to 33) finished on 20 December and were remeasured with trial blurs up to 340 px. collect-c (camera 2, D 33–100) was sent on 22 December, but now belongs to Phase 6 (decision of 22 December) |
| 4. Network and loss | code done and tested on synthetic data |
| 5. Overfit test | **passed (2026-12-22)** after two failures: the network learned dots, then too slowly. Fixed by starting B equal to A, and 1000 epochs at lr 0.003 (see Results) |
| 6. Train, choose λ | done (22 December): λ = 0, confirmed by the students; B beats A on validation in both ranges, by about 18%. What B adds (structure or noise) is left open until after Phase 5 |
| 7. Closed-loop validation | **done (22 December): B does not meet the rule; the refitted A is better in every band** (see Step 7 below) |
| B, second form (forward model) | untiled done (22 December): overfit passes, but trained it predicts the blur barely better than g and moves A's map by under 1%, so no closed loop. Tiled: done (23 December), see the Results table: meets the rule against the tile-aware A, loses to the plain map outside 13-30 px |

## Step 1: the learning setup

*Drafted by Claude at the students' request, confirmed by the students on 2026-12-20.*

**Q1. In training the input is the measured r (noisy), at test time the desired r\* (clean). Why can
that hurt, and how does averaging help?**

- **Noise makes the network too careful.** Suppose we measure 24 px. The true blur may have been 20 px
  with an error upwards, or 28 px with an error downwards. The network learns to answer with something
  typical for all of these, so its answers are pulled towards the middle of the data. At test time
  r\* has no error, but the network still holds back: too little D for large blurs, too much for
  small ones.
- **Averaging makes the noise smaller**, and the pull with it. Averaging over 3 seeds would cut
  independent seed noise by about √3, but it costs three times the BokehNet runs.
- **For us this effect should be small above the dead zone.** Seed noise was 0.4–3 px in Phase 2, on
  blurs of up to about 56 px. Each reading already averages over a 64 px patch, and we drop the
  unreliable ones. So we spend the runs on more scenes, not on more seeds.
- **The dead zone is the bigger mismatch.** A region left sharp reads about 2 px whether we asked for
  D = 0 or D = 6, so r ≈ 2 px does not tell which D was asked.

**Q2. If BokehNet's error didn't depend on content at all, what would Δ learn?**

- **Almost nothing.** The curve would already give the right D for every r, so Δ would be close to 0
  and B would equal A.
- If the curve itself were slightly off (it was measured on flat cards, not on scenes), Δ would learn
  that error: a small correction that depends only on r and looks the same on every image.
- **So this is what to look for:** if Δ changes between textures or near edges at the same r, B is using
  the image. If it only follows r, then a better curve would do the same job.

## Step 2: training scenes

Random Blender scenes with only a sharp image and its depth. They are collages, not rooms: what
matters is variety in texture, depth and highlights.

| Part | Choice |
| --- | --- |
| Light | 70% HDRI, 30% two area lights plus weak ambient light |
| Background | a textured wall 7–20 m away, tilted in half of the cases. In 40% of the HDRI scenes there is no wall, and the HDRI shows |
| Floor | half of the scenes |
| Objects | 5–10, about half models and half textured cubes, spheres and planes. At least one nearer than 1.5 m, one between 1.5 and 4 m, and one beyond 4 m |
| Object size | 12–45% of the image width, whatever the real size, so that far objects still hold 64 px patches |
| Textures | at most 1 texel per image pixel on walls, cubes, spheres and planes, as on the calibration planes |
| Highlights | 0–8 small glowing spheres, about 5 px wide. One that stays hidden behind an object is left out |

Objects reach out to about 15 m, not 20 m, because each must fit in front of the wall.

**Laptop trial** (Blender 5.2.5 on the CPU, half size, 48 samples, 1k HDRIs): the 6 trial scenes and 3
scenes without a wall rendered without errors. All 57 models load with no missing textures, and none is
larger than its catalogue size, so no helper objects show. Grain and final quality can't be judged from
this; that needs the full-size trial on the cluster.

**Cluster trial (2026-12-20):** the students looked at the 6 full-size scenes and approved them. A
close look at `train_0000` shows no grain. The full render of 120 scenes was started.

**What we checked on the 6 trial scenes:** texture, highlights, range of depths, stray helper objects,
missing textures (magenta), and grain. Grain matters because the ruler could take it for texture.

Run:

1. `python scripts/fetch_polyhaven.py` (where there is internet; about 3.4 GB of new files)
2. `bash jobs/render_train.sh 6`, then look at them in `notebooks/phase4_browse.ipynb`
3. `bash jobs/render_train.sh` for all 120

## Step 3: collecting (request, result) pairs

For each training scene and 3 random cameras: build the map D from the depth, run BokehNet
(untiled), and measure the blur r on 64 px patches every 32 px (a 31 × 31 grid). That is 360 runs.
The focus is always on a surface in the picture. The cameras differ in the largest D of their map:

| Job | Cameras | Largest D | Runs |
| --- | --- | --- | --- |
| collect-a, collect-b (finished) | 0 and 1 | 10 to 33 | 240 |
| collect-c (sent 22 Dec; **for Phase 6 only**, kept in `data/collect_large`) | 2 | 33 to 100 | 120 |

**A patch is valid** (counts in the loss) if all of these hold:

- its confidence is at least 0.7, and its best fit is not at the end of the trial blurs (340 px);
- D varies inside it by at most 5% of its mean, or 0.25 if that is larger;
- **the disc rule:** over the patch plus half a blur width around it, signed D ranges over at most 10%
  of the patch's D, or 1 unit if that is larger. The blur width is taken as 2.9 px per unit of D, the
  high end of what untiled BokehNet drew on our first 2 scenes. Check this number against the untiled
  curve.

The network needs a value of r everywhere, so an unreadable patch gets the nearest readable value. It
never counts in the loss itself.

**Why the disc rule?** A wide blur near a depth edge mixes two depths, and then no single disc is the
right answer. We checked this on 2 scene layouts with 5 cameras, blurred by a known amount (2.4 px per
unit of D). Error of r in valid patches:

| D | without the disc rule: typical / worst tenth | with it: typical / worst tenth |
| --- | --- | --- |
| 8–33 | 0.5–3.8 px (126 px for one camera) / 3.5–206 px | 0.3–0.7 px / 0.9–2.5 px |
| 60–80 | 4–21 px / 16–85 px | about 6 px (4% of the blur) / 10 px |

Between 33 and 60 these cameras left only one valid patch. An earlier check with one more camera (up to
D = 50) gave 0.6 px typical there, against 11 px near edges.

The price is fewer patches, and fewer from small or tilted objects. On the 4 runs collected so far,
valid patches fell from 2,475 to 1,623. On `train_0000_0`, the ring of too large readings around the dark
cube is gone. A few outliers can remain.

**How many patches does camera 2 give?** Simulated on 2 scenes with 25 cameras each, before the
confidence rule: on average about 65 per run at D = 33–60 and 48 at D = 60–100. In about a quarter of the
runs there are none above 33. After the confidence rule there will be fewer.

**Two checks behind these choices** (laptop, before any BokehNet run):

- *How far can a 64 px patch measure?* Textures blurred by a known amount, plus noise. (A later check
  on 2 cards at 100, 160 and 230 px: median error below 1%, with 11–98% of the patches passing.) No reading with
  confidence ≥ 0.7 was off by more than 10%, up to 100 px. What drops is how many patches pass. This
  is an easy case: one blur level over the whole image.

  | blur (px) | 10 | 20 | 40 | 60 | 80 | 100 |
  | --- | --- | --- | --- | --- | --- | --- |
  | 64 px patches that pass | 68% | 57% | 40% | 30% | 27% | 31% |
  | 96 px patches that pass | 70% | 62% | 47% | 37% | 32% | 36% |

- *Which D would random cameras give?* The depths of the 9 laptop trial scenes, 12 cameras each, only
  patches with nearly constant D:

  | largest D allowed | D < 8 | D = 8–33 | D > 33 |
  | --- | --- | --- | --- |
  | 33 | 30% | 70% | 0% |
  | 50 | 23% | 58% | 19% |
  | 100 | 13% | 41% | 47% |

**Order of the jobs:**

1. *Done, 20 December.* Let collect-a and collect-b finish with the code they started with. **No `git pull` in `~/bokehfid`
   until then**, and no new job, because a new job pulls too. Their files would record the wrong
   commit. If one is killed, restart it before pulling.
2. Pull, then `bash jobs/collect_phase4.sh --remeasure`. It measures the saved images of `data/collect/`
   again, with trial blurs up to 340 px, and writes to `data/collect_wide/`. BokehNet doesn't run. All runs must
   be measured alike, because confidence depends on the trial blurs. Under an hour.
3. `bash jobs/collect_phase4.sh --cameras 2 --count 1`, then
   `python scripts/reports/phase4_one_scene_figure.py train_0000_2`, and look at it.
4. `bash jobs/collect_phase4.sh --cameras 2`. About 2 GPU-hours, at about 58 s per run.

In the last panel of the figure, r − g(D): is there structure, or only noise?

**What we see in the one-scene figure** (Claude's draft, 22 December, written at the students' request; check it):

The figure's last panel used the old *tiled* curve, so its even red is mostly "untiled blurs more than tiled", not
BokehNet's error. With the untiled curve refitted on the train scenes, the residual r − g(D) splits into three parts:

| | first pair (train_0000_0, 360 valid patches) | 36 validation runs, median (10-90%) |
| --- | --- | --- |
| constant offset for the whole run | −2.8 px (−5%) | +0.5 px (−2.3 to +5.3 px; −14% to +16%) |
| spread around it | 6.2 px | 3.8 px (0.5 to 10.6) |
| share of that spread between objects (patches grouped by D, to 1 unit) | 38% | 30% (2% to 80%) |
| correlation of what is left, patches two apart (no shared pixels) | −0.12 | 0.30 (−0.06 to 0.47) |

- **There is structure, mostly at the level of whole runs and whole objects.** Each run has its own offset, up to ±15%, larger
  than Phase 2's seed noise at the same blur (0.4-3 px), and about a third of the rest is shared by the patches of one object.
- **Inside an object it is close to speckle:** neighbours two patches apart barely agree (0.30 median, −0.12 on the first pair).
- **But the image does not predict the structure.** The forward model, which sees the image, explains only 3% of the error
  (validation, Step "B, second form"). So the structure comes from something the network cannot read off a 256 px image.
  The likeliest candidate is the seed: every run has one seed, and a seed can shift a whole run. Untested: rendering a few
  validation runs again with a second seed would show whether the run offsets follow the scene or the seed.
- **Answer to Step 3:** structured in appearance (objects and runs in one colour), noise for B's purposes (not predictable
  from what B sees).


- Whole objects or textures in one colour: BokehNet's error depends on content, and B has something to
  learn.
- Random speckle: mostly noise, and B probably can't improve much on A.

## Step 4: the network and the loss

The network gives `D̂ = g⁻¹(r) + scale · U-Net(r, image)`, clamped to 0–100. `g⁻¹` is Correction A and
stays frozen. The U-Net has about 1.9M parameters, and `scale` is learned, starting at 0.1, so training
starts close to A.

The loss is the mean of |D̂ − D| · 8 / max(D, 8) over the valid patches, plus λ times the mean jump
between neighbouring pixels of D̂ (total variation), which keeps the map smooth. Up to D = 8 that is the
plain error. Above it, the same percentage costs the same at every D. Each valid patch counts with its
middle 8 × 8 map pixels, so neighbouring patches touch.

Training: AdamW, learning rate 1e-3 falling to 0 (cosine), batch 8, 100 epochs, random flips. After each
epoch we log the validation error of D for B and for A on the same patches: weighted as in the loss,
and plain for D = 0–8, 8–33, 33–60 and 60–100. We keep the network with B's lowest weighted error.

**Laptop check** on 4 made-up runs (128 px crops, λ = 0): the error of D falls from 2.4 to 0.1 in 150
steps, so the network can learn. The real overfit test is Step 5.

## Steps 5–7: how to run, and what is fixed in advance

Run, as GPU jobs:

1. Overfit test, on any 4 re-measured runs:
   `python scripts/train_correction.py --overfit-n 4 --epochs 1000 --lr 3e-3 --lam-tv 0 --name overfit4_e1000_lr3`.
   It only checks the code, so any curve is fine here. It passes if the plain error of D is under 0.5 in each range of D
   and the maps show whole patches corrected (`scripts/reports/phase4_overfit_maps.py`). 300 epochs at lr 1e-3 is not
   enough on full-size images. **Passed on 2026-12-22.**
2. The same with `--lam-tv 0.1`, to see the map get smoother. **Done.**
3. Real training, once all scenes are collected and the untiled curve exists: one run each with
   `--lam-tv 0`, `--lam-tv 0.01` and `--lam-tv 0.1`.

**Fixed before seeing any results:**

- λ is chosen from 0, 0.01 and 0.1, by the weighted error of D̂ on the validation scenes only. The total loss
  contains λ, so it can't be compared between runs.
- B is compared with A on the same valid patches, separately for each range of D. B helps in a range
  only if its error there is below A's. The ranges are D = 0–8 and 8–33. Above 33 is Phase 6
  (decision of 22 December).
- The overfit test passes only if the error is close to 0 over the whole middle of the patches.
- The test scenes stay locked until Phase 5.

**Is the dataset large enough?** Claude's suggestion: train on 25%, 50% and 100% of the training
scenes, with the same validation scenes. If the validation error still falls clearly from 50% to 100%,
more scenes should help, and we go to 240. If it is flat, they won't.

## Step 7: closed loop on the validation scenes (untiled): design and rule, fixed 2026-12-22 before any result

**What runs.** The 36 validation runs of Phase 3 Step 6 (18 validation scenes x collected cameras 0 and 1). "None" and
both A curves already exist for exactly these runs (`data/collect_wide` and `runs/phase3/val_loop`); only B is rendered
(`jobs/phase4_closed_loop.sh`, about 36 x 72 s, 45 minutes of GPU). The same camera, seed and wanted map (r\* = 2 |D|),
so the methods are compared patch by patch. The physical lenses of the Notion prompt (f/1.8, f/2.8, with the emissive
spheres) are left to Phase 5, where the test scenes use them. The script is `scripts/closed_loop_val.py` with
`--methods B` (the name in the prompt was already Phase 3's); `correct_B` is in `src/bokehfid/correction.py`;
`scripts/analyze_b_loop.py` scores it.

**The rule (students' decision, mirrors Phase 3).** B succeeds against the refitted A if, on the patches valid in all
outputs: its typical error is smaller at 13-30 px and at 30-56 px; its |bias| in those two bands is no worse than A's by
more than 0.3 px; and its typical error at 2-13 px is no more than 0.3 px worse. A's numbers to beat (Phase 3, 36 runs)
are 0.69 / 1.69 / 3.75 px at 2-13 / 13-30 / 30-56, with biases -0.13 / +0.44 / +0.50. Above 56 px is shown, not judged.
Also reported, not part of the rule: in how many runs B beats A per band. We have one seed per run and seed noise is
0.4-3 px, so differences under about 0.3 px are not reliable.

**What the loop cannot see.** With λ = 0 the loss only constrains the middles of valid patches, and the loop scores only
valid patches. Outside them B's map is unconstrained. A look at one validation run before any job (train_0023_0, the
real checkpoint, the wanted map at 256 px enlarged to 1024) showed that B's map is a smoothed version of A's: it sees r\*
only on the 31 x 31 patch grid, so depth edges (the wheelchair, hydrant, lantern) are smeared. Inside the valid patches
B - A is small (mean |B - A| 0.77 on that run, 0.09 on train_0003_0); elsewhere B moves D by more than 1 on 43% of the
map there (20% on train_0003_0). `analyze_b_loop.py` prints this number for all runs, and the output images show the rest.
If it hurts the image near objects, that is a reason to look at λ > 0 and at the Phase 5 test, where every patch counts.

- **Result (22 December, 36 validation runs, 10,751 patches valid in all four outputs): the rule is NOT met.** Typical error in px
  (bias), none / card-curve A / refitted A / B:

  | wanted blur | none | A (card) | A (refit) | B |
  | --- | --- | --- | --- | --- |
  | 2-13 px | 1.28 (+1.28) | 0.88 (+0.77) | **0.76 (-0.13)** | 0.98 (-0.02) |
  | 13-30 px | 3.62 (+3.62) | 2.24 (+1.92) | **1.69 (+0.44)** | 1.97 (-0.91) |
  | 30-56 px | 10.53 (+10.53) | 7.39 (+6.02) | **3.75 (+0.50)** | 5.32 (+0.19) |
  | 56+ px (shown, not judged) | 14.88 | 8.54 | 5.21 (-1.84) | 6.48 (-3.78) |

  B is worse than the refitted A in every band: 13-30 px 1.97 against 1.69 and the bias worse by 1.35 px (limit 0.3);
  30-56 px 5.32 against 3.75; 2-13 px 0.22 px worse (inside the 0.3 allowed). B beats A in fewer than half of the runs in
  every band (9 of 21, 7 of 24, 10 of 23, 0 of 5). B still beats no correction and the card-curve A at 13-56 px.
  (A's 2-13 px figure is 0.76 here and 0.69 in Phase 3 because the patch set is now the one valid in all four outputs.)
- **B's map moved away from A by 0.36 inside the valid patches and by 1.05 elsewhere, by more than 1 on 30% of the area.**
  The loop cannot judge the second part.
- **Why the offline win did not carry over (a check, not yet a proof).** B's bias gets more negative with blur (-0.02,
  -0.91, +0.19, -3.78 px): it under-asks at large blur. Feeding the network the clean blur that the refitted curve gives for
  the true D, as the closed loop does, instead of the measured blur it was trained on: B asks for 1.0 D too little at D =
  16-24 and 1.6 D too little at D = 24-34, where A is within 0.1. With the measured blur the offline test hid most of this.
  This is the question Step 1 asked: training inputs are noisy measured blurs, the closed loop feeds the clean wanted blur.

## B, second form (forward model): design and rules, fixed 2026-12-22 before any result

**Why a second form.** The students still want a tiled B, but not the recipe that failed untiled. The likely cause of the
failure is the direction of the regression. The first B learned "which D produced this measured blur" (an estimate of D
given a noisy r, which shrinks towards the middle), while the loop asks "which D gives this clean blur". The second form
learns the direction BokehNet goes: **r̂ = F(D, image [, tiles' lowest D]) = g(D) + δ**, where g is the curve A inverts.
The measurement noise is now in the target, so F estimates the mean blur for a given D, which is what the loop needs. At use
time F is inverted numerically. Two more lessons are built in. F starts equal to g, so inverting a new F gives exactly A.
And B only adds a **smooth correction to A's full-size map**, so depth edges stay as sharp as A's (the first B rebuilt the
map from the 31 x 31 grid and smeared them).

**How it is inverted** (`forward_net.invert`, `correct_B_forward`). Start from A's map D_A. A promises the blur g(D_A).
Keep a correction c at 256 px. Each round, predict the blur of D_A + c with F (tiled: with the tiles' lowest D of that very
map), compare it with A's promise, both seen through the patch grid as a measurement would, and take a damped Newton step
(half the difference divided by g's slope). Stop when c moves by less than 0.05 anywhere, after at most 60 rounds. On a
stress test (F 3 px below g everywhere, a hard edge) it settles in 28 rounds untiled (6 s on a laptop CPU) and 45 tiled (13 s).

**Decisions (students, 2026-12-22):**
- **Loss: relative above 16 px.** |r̂ − r| · 16 / max(r, 16): plain px up to 16 px (about D = 8, the first B's knee),
  the same percentage costs the same above. No smoothness term: the map is F's input now, not its output.
- **Cap: B moves A's map by at most max(1, 25% of A's D) per pixel.** It stops a poorly trained F from asking for
  something wild where it has little data. The price: a true correction larger than 25% cannot be reached. The loop prints
  how much of the map sits at the cap.
- **Tiled data: 240 runs** (120 scenes x cameras 0 and 1, about 11 GPU-hours), the same cameras, seeds, measurement and
  valid-patch rule as untiled, into `data/collect_tiled` (never mixed with untiled data: the dataset refuses a mixed folder,
  and training refuses a curve of the other mode). Each run also stores the tiles' lowest D (`D_tile_low_256`), F's fifth input.
- **Order: the tiled collection starts now, in parallel** with the untiled test of the second form.

**Proposed by Claude, confirm before the overfit result:** the overfit test of F passes if the plain error of r over the
masked middles is under 1 px in each band of r (2-13, 13-30, 30-56 px), plus a look at the predicted maps. (The first B's rule
was 0.5 D, about 1.1 px.)

**Rule for the untiled closed loop (fixed now, the same as Step 7):** against the refitted A, on the patches valid in all
outputs, the typical error is smaller at 13-30 and 30-56 px, the |bias| there no worse by more than 0.3 px, and the typical
error at 2-13 px no more than 0.3 px worse. `analyze_b_loop.py --b-method B_fwd` checks it. The tiled rule waits for the
tiled A (Phase 3).

**Tiled B, built on Phase 3's tile-aware A (students, 22 December).** Phase 3 decided that the tiled B starts from the
tile-aware A, the tile model of Phase 3 (section 5.4 of the paper) as it was fitted on the calibration scenes, **without a
refit** (students, 22 December: "we already decided to be based on the tile-aware A"). An early look at the two tiled
training runs on the laptop (one scene, 737 valid patches) showed that this model predicts about 1.4 px too little blur
there (the card curve about 1.5 px), better only at 13-30 px (0.99 against 2.12 px); one scene is weak evidence, and a refit
on the tiled train split stays possible, because the tile model is a file (`reports/response/tile_model.json`) and
the code takes it as an argument. What changes in the code for tiled:
- **The forward model's baseline is the tile model**, not g(D): r̂ = tile_model(D, q) + δ, with q = the tiles' lowest D / D
  (the network's extra input, `D_tile_low_256`). A new network predicts what the tile-aware A assumes.
- **The inversion starts from the tile-aware A's map** and adds the same smooth, capped correction (25% of A's D, at least 1).
  A new network inverts to exactly the tile-aware A. Each round re-reads the tiles' lowest D of the map it is trying.
- **The checkpoint carries the tile model** and the loop refuses a checkpoint trained on another one.
- **No anchors.** The tile-aware A has none, so the tiled B's maps have none, and the collected maps (none) match.
- **Closed loop:** `closed_loop_val.py --tiled` (methods A_tile, B_fwd) on the 36 validation runs of `data/collect_tiled`,
  scored by `analyze_b_loop.py --tiled`. **Rule, proposed by Claude, the same as untiled and fixed before any tiled B
  result:** against the tile-aware A on the patches valid in all three outputs (none, A, B), B has a smaller typical error at
  13-30 and 30-56 px, |bias| there no worse by more than 0.3 px, and no more than 0.3 px worse at 2-13 px. The bar is the
  tile-aware A on the validation scenes, which has not been run there yet: its Phase 3 numbers (2.45 / 2.85 / 5.50 px) are from
  the calibration scenes, and none of the tiled A's passed its rule against no correction at 30-56 px. The tiled A's validation
  loop (36 runs, about 75 min) therefore comes first.

**Order of work.** Overfit test of F (4 runs, 1000 epochs, lr 3e-3), training (lr 1e-3, 100 epochs), the offline check (does
F predict the measured blur better than g, per band of r: logged as mae_B / mae_A), a look at the inversion on 2
validation runs, the closed loop on one scene, then all 36.

**Result, untiled (22 December).**
- **Overfit test: passed.** Error of r 0.09 / 0.07 / 0.12 px at 2-13 / 13-30 / 30-56 px (g alone: 4.5 / 3.8 / 5.5), far
  under the proposed 1 px.
- **Training (`fwd_s0`): almost no gain over g.** Validation, F / g: weighted 1.63 / 1.68; plain 3.43 / 3.44 px; 2-13 px
  0.98 / 1.16; 13-30 px 2.54 / 2.56; 30-56 px 4.99 / 4.93. Best epoch 5 of 100. Training error barely falls either (1.56 to
  1.52), so this is not overfitting: there is little to learn.
- **Inversion on 3 validation runs** (train_0003_0, train_0023_0, train_0003_1, at 256 px enlarged): settles in 4-5 rounds,
  nothing at the cap, A's map moves by 0.04-0.12 D on average (under 1%).
- **Reading.** Once D is known, the image adds almost nothing to the blur untiled BokehNet draws; the 3.4 px left looks like
  seed noise and per-run offsets that no input predicts. The first B's 18% offline gain was most likely the shrinking of a
  noisy regression, not knowledge of the image. (Evidence for the "structure or noise" question, which stays formally open
  until after Phase 5.)
- **Tiled pilot:** 363 and 374 valid of 961 patches (untiled: 373 per run); 120 scenes, 240 runs, about 125 s per run.

## Reflection questions (Claude's draft, 22 December, written at the students' request; check it)

**1. B learned BokehNet on our Blender style. What would we expect on real photos, and how would we test it?**
Correction A should transfer better than B. A only describes how BokehNet turns a number in the map into blur, which is
mostly about the model and not the picture. B's image-dependent part learned Blender textures, lighting and perfectly sharp
all-in-focus inputs; real photos have sensor noise, compression, slight blur in the "sharp" input, and depth maps that come
from an estimator and are wrong near edges. Since untiled B found almost nothing to learn from the image, there is also
little to lose. **Test:** the ruler needs no ground truth, only the sharp input and BokehNet's output. Take real photos shot
at a small aperture (nearly all in focus), ask BokehNet for constant maps D = 0, 5, ..., 33 (no depth needed), and measure r
with the same ruler and validity rules. Compare that curve with the Blender curve: if they agree, A transfers. For B, add
real photos with an estimated depth map and run the closed loop on them, judging only patches far from depth edges.

**2. If B wins on validation but not on the test scenes (Phase 5), what are the two likeliest reasons?**
(a) **The test scenes are a different distribution.** Validation scenes are procedural, like the training scenes (other
assets, same generator); the test scenes are hand-made scenes with physical lenses (f/1.8, f/2.8) and emissive spheres, so
B meets maps and content it never saw. (b) **Validation was used to choose.** λ, the epoch and the learning rate were picked
on 18 validation scenes with one seed each, so the validation number is optimistic, and differences under about 0.3 px are
within seed noise. We already saw a third reason inside Phase 4: an offline win (error of D) that did not survive the
closed loop, because the offline metric is a proxy.

**3. Could we have trained C end to end through BokehNet? What would it cost?**
In principle yes: render with C's map, measure the blur, and backpropagate the error into C. Two things stand in the way.
**Memory and time:** the gradient has to go back through all 28 sampling steps of a 12B-parameter FLUX transformer at 1024
px. Storing the activations of 28 steps does not fit in 80 GB, so it needs gradient checkpointing, which roughly triples the
cost: about 3 minutes per training example instead of 60 s for one render, and thousands of examples over many epochs is
weeks of A100 time. **The ruler is not differentiable:** it picks the best of a list of trial blurs per patch; a soft
version (a weighted average over the trial blurs) would be needed. The cheap middle way is the one B's second form takes: a
small network learns BokehNet-plus-ruler as a differentiable stand-in, and the correction is found through it. That only
works if the stand-in is accurate, which here it is no more than the curve itself.

**Result, tiled forward model, offline (23 December; `fwd_tiled_s0`, 204 train / 36 validation tiled runs, built on Phase 3's
tile model, no refit).** Validation error of the predicted blur r, network / tile model alone (saved epoch 43 of 100):
weighted 1.643 / 2.296 (-28%); plain 2.86 / 3.89 px; 2-13 px 1.54 / 2.17; 13-30 px 2.10 / 3.21; 30-56 px 4.37 / 5.42.
Unlike untiled (3%), the gain is clear. The tile model alone is biased low (-3.05 px on the validation runs; -2.8 at 13-30
px, -4.1 at 30-56 px), the same direction as the first look at one scene.
- **Two controls (laptop, validation pixels):** (1) rescaling the tile model by a single factor fitted on the train runs (x1.09):
  weighted 2.078, so the network is 21% better than a plain recalibration. (2) The trained network with the image blanked (it
  still sees D and the tile): 1.734, against 1.643 with the image. **Most of the gain comes from D and the tile, not the image
  (about 5%).** A reading, not a proof: much of it may be what a refit of the tile model on the training scenes would also
  give (the students chose to keep Phase 3's model as it was fitted). So if the tiled B wins the loop, "B uses image content"
  is not what the result says.
- **Overfit test (4 runs, 1000 epochs, lr 0.003): the rule is NOT met in two bands** (error of r 1.43 px at 2-13 px, 0.25 at
  13-30, 1.32 at 30-56; tile model alone 2.45 / 6.73 / 3.84) and the curve was still falling (plain error 1.07 at epoch 600, 0.96
  at 1000). Not a sign of a bug, but the criterion fixed beforehand is not passed. Rerun with 3000 epochs, no other change.

## Decisions we made

- 2026-12-22: **no untiled closed loop for the forward model.** It moves A's map by under 1%, so the loop would give A
  again, and the rule needs B to be better. Untiled Phase 5 keeps the refitted A. The forward model goes on to the tiled
  mode, where the tile rule gives it something to learn.

- 2026-12-22: **a second form of B, a forward model inverted at use time,** for tiled and first tested untiled. See the
  section above for the design, the loss (relative above 16 px), the cap (25% of A's D, at least 1) and the rules. If it
  passes the untiled rule, whether untiled Phase 5 uses it instead of the refitted A is a new decision for the students.
- 2026-12-22: **tiled Phase 4 data: 240 runs, cameras 0 and 1, in `data/collect_tiled`,** collected now in parallel.

- 2026-12-22: **untiled B is not carried into Phase 5.** B does not meet the rule fixed beforehand (the refitted A is better
  in every band of the closed loop), and the students accepted the result without a second attempt. The untiled final test
  uses the refitted A; B is reported as a negative result: content awareness did not help in this form, probably because it
  was trained on noisy measured blurs and is asked with clean wanted ones (a check, not a proof). A fix would train the
  forward direction, the blur given D and the image, and invert it. (Tried the same day as B's second form, see above.)

- 2026-12-20: **validation scenes have their own textures, models and HDRIs.** We pick λ and the best
  checkpoint on validation, and the test scenes hold only assets the network has never seen, so
  validation should ask the same question. The price is a probably higher validation error.
- 2026-12-20: **largest D = 33**, with 64 px patches. 33 is what Correction A asks for at 56 px, the
  largest blur in our calibration scenes. For larger requests we use Correction A, because B never saw
  them. ***Reversed the same day,*** see the next three points.
- 2026-12-20: **B covers D = 0 to 100.** Nobody has tested A above 33, so we don't rely on it there. One
  more camera per scene (120 runs) has its largest D between 33 and 100. The 240 runs up to 33 stay.
  A is used only beyond the largest blur B was trained on. ***Reversed on 2026-12-22,*** see below.
- 2026-12-22: **back to D ≤ 33 for B; large D moves to a new optional Phase 6.** Our lenses need at most
  56 px (D ≈ 25 untiled, ≈ 33 tiled), and the final test scenes never go higher. Above that the ruler is
  unreliable near depth edges and few patches pass. B trains only on cameras 0–1 (collect-a and collect-b).
  collect-c (camera 2, D 33–100) is kept in `data/collect_large` for Phase 6, so it never mixes into
  `data/collect_wide`. The bands 33–60 and 60–100, the "B against A above 33" rule and the "one more
  large-D camera" rule move to Phase 6. This reverses the previous point.
- 2026-12-20: **relative loss above D = 8.** With the plain error, 10% off would cost 10 at D = 100 and 1
  at D = 10, and large D would rule training. The price: large D is fitted less exactly in absolute units.
- 2026-12-20: **the disc rule** for valid patches, for all runs. It costs about a third of the patches.
- 2026-12-20: **D may vary by 5% inside a valid patch** (at least 0.25). Confidence ≥ 0.7 and no texture
  limit, as in Phase 2.
- 2026-12-20: **save the focus side** (in front or behind) with the data, but don't give it to the
  network for now.
- 2026-12-20: **B is trained only as a residual over A**, without a from-scratch comparison. We have
  little data, and the curve already explains most of the behaviour. The price: we can't say how much
  starting from A helped.
- 2026-12-20: **network of 1–2M parameters.** A larger one memorizes about 100 training scenes more
  easily.
- Collection is **untiled**, following the Phase 3 decision.

## Results

| | |
| --- | --- |
| Training scenes (planned: 102 train, 18 validation) | 102 train, 18 validation: 204 + 36 runs (cameras 0 and 1) |
| Valid patches, train / validation | 76,163 / 10,867 |
| Time per BokehNet run, with measuring (A100, 28 steps) | untiled **60 s** (about 6 s of it measuring; 240 runs, nearly all 58–60 s). Tiled about 125 s (about 15 s measuring; first runs of the tiled collection) |
| What r − g(D) looks like | structured per run (offset up to ±15%) and per object (about a third of the rest), speckle inside objects; but not predictable from the image (forward model: 3%). See Step 3 (Claude's draft, at the students' request) |
| Overfit test (4 runs, λ = 0, 300 epochs) | not passed. Error of D at the patch centres: 8.76 → 0.19 (λ = 0) and 0.14 (λ = 0.1). In the rest of the valid area: 8.91 and 8.66, against 8.76 for A |
| Overfit test again, with the new loss and patch rule (same 4 runs, λ = 0, 300 epochs, laptop CPU) | not passed. Plain error of D over the middle of the patches: 8.82 → 6.90 (D = 0–8: 3.96 → 1.71; D = 8–33: 9.14 → 7.23). That run used the tiled curve, so A's error was 8.8 |
| Cause, and the fix (22 December) | The residual started small and noisy: `scale` 0.1 and a randomly initialised last layer, so B learned far too slowly. Now the last layer starts at zero and `scale` at 1, so **B equals A at the start**. Then 300 epochs at lr 0.001 on the 4 runs (refit curve, A's error 1.93) reached 1.03 (laptop and GPU), still falling, and the learning rate decays to 0 at epoch 300 |
| Overfit test, passed (22 December; GPU, 1000 epochs, same 4 runs, plain error of D over the middle of the patches, A = 1.93) | lr 0.001, λ = 0: 0.125 overall, but **1.03 for D = 0–8** (fails the rule). **lr 0.003, λ = 0: 0.055 (0–8: 0.058, 8–33: 0.055). lr 0.003, λ = 0.1: 0.055 (0–8: 0.066, 8–33: 0.054)**. 98.4% of the pixels within 0.5. The maps show whole patches corrected, with thin contour lines of error (at most 2.8) only at patch borders. λ = 0.1 gives a slightly smoother map (TV 0.249 against 0.275) |
| Learning rate for the real trainings | 0.001, the default (students' decision, 22 December). The overfit test needed 0.003 only to memorise 4 images in 1000 steps; real training has about 2600 steps |
| λ chosen | **0**, by the rule fixed beforehand (lowest weighted error of D on the validation scenes only), **confirmed by the students on 22 December**. The margin is small: weighted error 0.728 for λ = 0, 0.744 for 0.01, 0.741 for 0.1, one seed each, so the TV term makes no real difference |
| Validation error of D, A / B (λ = 0, saved epoch 68 of 100, lr 0.001; 36 runs, 695,488 pixels) | weighted (the loss): A 0.855, B **0.728**. Plain, in Genfocus units: all 1.47 / **1.20**; D = 0–8: 0.83 / **0.73**; D = 8–33: 2.12 / **1.69**. B is better than A in both ranges (−18% overall, −12% at 0–8, −20% at 8–33). Mean square error of D: A 5.70, B 3.41 (−40%) |
| Where the error comes from (validation, mean square error of D) | A: 39% is a constant offset per run (one whole run too blurred or too sharp), 61% varies inside the runs. B: 37% and 63%. B removes about the same share of both parts (offset 2.22 → 1.26, inside 3.48 → 2.15). Where A's error in a run is large, B moves D the opposite way (A +5.39 → B −1.90; A +4.93 → B −3.63; A +4.23 → B −1.05), so B partly learns "this scene blurs too much". B is closer to the truth than A at 65% of the pixels |
| Training against validation | no overfitting: at epoch 100 the training loss (0.741) equals the validation loss (0.745), and validation is flat after epoch 60–80. The leftover is noise that nothing can remove, or structure this network doesn't capture; the numbers can't tell which |
| Structure or noise? (the students' reading of the figure below) | **left open on purpose (students' decision, 22 December): decided after Phase 5.** *Claude's draft after the untiled final test (23 December; the students check it):* **noise, for B's purposes.** B's offline gain (-18% error of D) did not hold on 8 scenes it never saw: untiled, B has a median blur error of 1.57 px against 0.89 px for the refitted curve alone, is worse than the curve in 5 of 8 scenes, under-blurs (bias -1.04 px) and has the worst LPIPS (0.132 against 0.096 for no correction). The structure in r - g(D) (per run and per object) is real, but the image does not predict it (forward model: 3%), so a network that reads the image cannot use it; what it learned from the validation scenes behaves like the shrinking of a noisy regression. See phase5.md |
| Closed loop on validation, typical error in px, none / A (refit) / B | 2-13 px: 1.28 / 0.76 / 0.98; 13-30 px: 3.62 / 1.69 / 1.97; 30-56 px: 10.53 / 3.75 / 5.32. **B does not meet the rule** |
| B, second form: overfit test (4 runs, 1000 epochs, lr 0.003) | passed: error of r 0.09 / 0.07 / 0.12 px at 2-13 / 13-30 / 30-56 px (g alone 4.5 / 3.8 / 5.5) |
| B, second form: validation error of the predicted blur, F / g (saved epoch 5 of 100) | weighted 1.63 / 1.68; plain 3.43 / 3.44 px; 2-13 px 0.98 / 1.16; 13-30 px 2.54 / 2.56; 30-56 px 4.99 / 4.93. Training error 1.56 → 1.52: not overfitting, little to learn |
| B, second form: inversion on 3 validation runs | settles in 4-5 rounds, nothing at the cap; moves A's map by 0.04-0.12 D on average (under 1%). No closed loop (students' decision): it would give A again |
| Tiled B (forward model on the tile model): overfit test, 3000 epochs (4 runs, lr 0.003) | **passed**: error of r 0.10 / 0.03 / 0.39 px at 2-13 / 13-30 / 30-56 px (tile model alone 2.45 / 6.73 / 3.84). At 1000 epochs it was 1.43 / 0.25 / 1.32: the earlier fail was too few epochs |
| Tiled closed loop on validation (23 December; 36 runs, 10,657 valid patches; typical error in px, bias) | 2-13 px: none 1.04 (0.00), tile-aware A 2.97 (+2.97), **B 1.27 (+1.06)**; 13-30 px: none 2.48 (-0.37), A 2.96 (+2.65), **B 1.65 (+0.41)**; 30-56 px: none 2.80 (-0.92), A 9.45 (+9.43), **B 4.95 (+4.38)**; 56+ px (5 runs): none 5.32, A 24.40, B 10.10. **Step 7 rule against the tile-aware A: met** (error smaller at 13-30 and 30-56 px, bias not worse, 2-13 px within 0.3). B's typical error is below A's in 20 of 21 / 22 of 24 / 20 of 23 runs per band |
| Tiled B against no correction ("none" = the plain map with NAIVE_UNITS, the collected run) | B beats none only at 13-30 px (1.65 against 2.48). At 2-13 px (1.27 against 1.04) and 30-56 px (4.95 against 2.80) the plain map is better. The tile-aware A over-blurs on these scenes (+2.65 px at 13-30, +9.43 at 30-56), so the rule's bar is low; B halves its error but keeps a bias of +4.4 px at 30-56 px. Students: this is also a result, not chased further (23 December) |
| Tiled B: inversion in the loop | all 36 settle (30-32 rounds on the first two runs); about 13% of the pixels sit at the 25% cap. B moved A's map by 2.58 D inside the valid patches and by more than 1 on 59% of the rest (not judged by the loop). Direction: B asks for less D than A (mean -1.4 on a map with mean 8.4) |
| Checkpoints (not in git: weights are never committed) | first B: `runs/phase4/train/tv0_s0/best.pt`; second form: `runs/phase4/train/fwd_s0/best.pt`; 7.5 MB each, on the cluster and on the laptop |

## Figures

- One collected scene (untiled; the last panel is r − g(D)): ![one scene](../figures/paper/one_scene.png)
- Overfit test, passed (curves): ![overfit passed](../figures/phase4_overfit_passed.png)
- Overfit test, passed (maps): ![overfit maps](../figures/phase4_overfit_maps.png)
- Overfit test, the first try, error at the patch centres only: ![overfit test](../figures/phase4_overfit.png)
- The dots, λ = 0.1 (bottom row: a close-up): ![dots](../figures/phase4_overfit_dots.png)
- Training curves, λ = 0: ![curves](../figures/phase4_train_curves.png)
- Four validation samples, evenly spaced in the list and not picked by how they look (image | A | B | true D | what B added; the outline is the valid area): ![val samples](../figures/phase4_val_samples.png)
  What the figure shows, in plain words (the students decide what it means): B's addition is a smooth map of large areas, not
  speckle, with the sign changing between regions. In the first sample it is almost nothing; in the others it lowers D over
  big areas (down by 2 or more, the colour limit). Where A's map has small dents inside a flat patch (third sample, roof),
  B keeps part of them.

## Checkpoint 4 report

```txt
RESULTS
- training scenes: 120 (val 18); valid patches: train 76,163 / val 10,867  (untiled; tiled: being collected,
  first two runs 363 and 374 of 961)
- what the r - g(D) residual looks like (structured / noise): structured per run (+-15%) and per object, speckle
  inside objects; not predictable from the image (forward model 3%), so noise for B's purposes
- overfit test: passed after two failures (start B equal to A; 1000 epochs at lr 0.003): error of D 0.055 (A 1.93).
  Second form: error of r about 0.1 px
- lambda_TV chosen: 0 ; val MAE D: A 1.47 vs B 1.20 (weighted 0.855 vs 0.728)  (untiled)
- closed-loop val (typical |r - r*| px, 2-13 / 13-30 / 30-56), untiled: none 1.28 / 3.62 / 10.53;
  A (refit) 0.76 / 1.69 / 3.75; B 0.98 / 1.97 / 5.32. B fails the rule. Second form: not run, its map is
  within 1% of A's
- closed-loop val, tiled (typical |r - r*| px, 2-13 / 13-30 / 30-56): none 1.04 / 2.48 / 2.80; tile-aware A
  2.97 / 2.96 / 9.45; B (forward model on the tile model) 1.27 / 1.65 / 4.95. B meets the rule against the tile-aware A,
  but is worse than no correction at 2-13 and 30-56 px (students: a result in itself)
- tiled overfit test: passed at 3000 epochs (0.10 / 0.03 / 0.39 px); failed at 1000
- runtime per BokehNet run now: 60 s untiled, about 125 s tiled (A100, with measuring)
FIGURES   phase4_overfit_passed.png, phase4_overfit_maps.png, phase4_train_curves.png, phase4_val_samples.png,
          phase4_closed_loop.png
SURPRISES / OPEN QUESTIONS
- B won offline (-18%) and lost in the loop. A forward model shows why: untiled, the image adds almost nothing
  to the blur once D is known; the inverse B's offline gain was most likely shrinkage of a noisy regression.
- Untiled Phase 5: none, card-curve A, refitted A, and B (first form) reported as a negative result?
- Tiled: B passes the rule only because the tile-aware A over-blurs on the varied scenes (+9.4 px at 30-56). Offline the
  gain was mostly D and the tile, not the image (image blanked: 1.73 against 1.64), so B is largely a recalibration of
  the tile model, and a refit of the tile model on these scenes was not tried (students' decision, not chased).
```

## What surprised us

- **B beat A offline and lost in the loop, and the reason is in the data.** Learned in the inverse direction, a noisy
  input makes the guess of D shrink towards the middle, which lowers the offline error without helping in the loop. Learned
  in the forward direction, the image turned out to add almost nothing once D is known (3%).

- **Our scenes need less D than we thought.** On the first 2 scenes, untiled BokehNet drew about 2.2–2.9
  px per unit of D. So 56 px, the largest blur our lenses need, is only about D = 20–25, not 33. Large D
  matters for stronger lenses than ours.
- **Some of what looked like BokehNet's error was the ruler's.** Near depth edges a wide blur mixes
  two depths (see the disc rule).
- **Measuring could have cost more time than BokehNet.** Fitting 961 patches one by one took minutes per
  image on the laptop. Computing them together gives the same readings in 15 s.

- **The overfit test looked perfect while the map was wrong.** The loss counts only the 2 × 2 pixels at
  each valid patch centre, 4% of the map. The network corrected those pixels and left the rest as A had
  it. λ = 0.1 did not prevent it. The validation error uses the same pixels, so it would have hidden
  this too.

## Open questions for Claude

- ~~Which stronger virtual lenses should Step 7 use?~~ Answered 22 December: none in Phase 4. Stronger lenses are the
  optional Phase 6, which re-renders the test scenes with them.
- Do planes in front of and behind the focus blur differently? Phase 3 Step 4 will show it. If so, the
  saved focus side can become an input of the network.

## Choices made by Claude, open to change until the full set is rendered

- **Validation scenes:** numbers 3, 9 and 16 of every 20 (18 of the first 120). The number decides, so
  no scene changes side if we add more.
- **Asset pool:** train 60 textures, 46 models, 12 HDRIs; validation 14, 11 and 4. Meant to be enough
  for 240 scenes, in case the learning curve shows that more data helps.
- **Samples:** 512 per pixel, the default of the calibration scenes.
