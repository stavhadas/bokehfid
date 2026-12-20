# Checkpoint 4

**Status (2026-12-20): in progress. There are no BokehNet results yet, so everything marked "pending"
is still open.**

| Step | Status |
| --- | --- |
| 1. Learning setup | done: drafted by Claude, confirmed by the students |
| 2. Training scenes | code done, 6 trial scenes approved, full render of 120 started |
| 3. Collect data | code done; first scene (2 runs) collected on the real BokehNet, to be interpreted |
| 4. Network and loss | code done and tested on synthetic data |
| 5. Overfit test | pending; needs 2 collected scenes |
| 6. Train, choose λ | pending; also needs the untiled curve from Phase 3 |
| 7. Closed-loop validation | pending |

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

For each training scene and 2 random cameras: build the map D from the depth, run BokehNet
(untiled), and measure the blur r on 64 px patches every 32 px (a 31 × 31 grid). That is 240 runs.
The focus is always on a surface in the picture, and the largest D of each map is between 10 and 33.

**A patch is valid** (counts in the loss) if its confidence is at least 0.7, its best fit is not at the
end of the trial blurs (140 px), and D varies inside it by at most 5% of its mean, or 0.25 if that is
larger. The network needs a value of r everywhere, so an unreadable patch gets the nearest readable
value. It never counts in the loss itself.

**Two checks behind these choices** (laptop, before any BokehNet run):

- *How far can a 64 px patch measure?* Textures blurred by a known amount, plus noise. No reading with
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

Run, as GPU jobs:

1. `bash jobs/collect_phase4.sh --count 1`
2. `python scripts/reports/phase4_one_scene_figure.py train_0000_0`, and look at the last panel,
   r − g(D): structure, or only noise?
3. `bash jobs/collect_phase4.sh`. About 5 GPU-hours, estimated from 57 s per untiled run (Phase 3) and
   15 s of measuring on the laptop.

**What we see in the one-scene figure:** pending (students).

- Whole objects or textures in one colour: BokehNet's error depends on content, and B has something to
  learn.
- Random speckle: mostly noise, and B probably can't improve much on A.

## Step 4: the network and the loss

The network gives `D̂ = g⁻¹(r) + scale · U-Net(r, image)`, clamped to 0–100. `g⁻¹` is Correction A and
stays frozen. The U-Net has about 1.9M parameters, and `scale` is learned, starting at 0.1, so training
starts close to A.

The loss is the mean |D̂ − D| over the valid patches, plus λ times the mean jump between neighbouring
pixels of D̂ (total variation), which keeps the map smooth.

Training: AdamW, learning rate 1e-3 falling to 0 (cosine), batch 8, 100 epochs, random flips. After each
epoch we log the validation error of D for B and for A on the same patches, and keep the network with
the lowest error for B.

**Laptop check** on 4 made-up runs (128 px crops, λ = 0): the error of D falls from 2.4 to 0.1 in 150
steps, so the network can learn. The real overfit test is Step 5.

## Steps 5–7: how to run, and what is fixed in advance

Run, as GPU jobs:

1. Overfit test, once 2 scenes (4 runs) are collected with `bash jobs/collect_phase4.sh --count 2`:
   `python scripts/train_correction.py --overfit-n 4 --epochs 300 --lam-tv 0 --curve reports/response/response_texture_c.json`.
   It only checks the code, so the tiled curve is fine here. The error of D must get close to 0.
2. The same with `--lam-tv 0.1`, to see the map get smoother.
3. Real training, once all scenes are collected and the untiled curve exists: one run each with
   `--lam-tv 0`, `--lam-tv 0.01` and `--lam-tv 0.1`.

**Fixed before seeing any results:**

- λ is chosen from 0, 0.01 and 0.1, by the error of D̂ on the validation scenes only. The total loss
  contains λ, so it can't be compared between runs.
- B is compared with A on the same valid patches.
- The test scenes stay locked until Phase 5.

**Is the dataset large enough?** Claude's suggestion: train on 25%, 50% and 100% of the training
scenes, with the same validation scenes. If the validation error still falls clearly from 50% to 100%,
more scenes should help, and we go to 240. If it is flat, they won't.

## Decisions we made

- 2026-12-20: **validation scenes have their own textures, models and HDRIs.** We pick λ and the best
  checkpoint on validation, and the test scenes hold only assets the network has never seen, so
  validation should ask the same question. The price is a probably higher validation error.
- 2026-12-20: **largest D = 33**, with 64 px patches. 33 is what Correction A asks for at 56 px, the
  largest blur in our calibration scenes. For larger requests we use Correction A, because B never saw
  them.
- 2026-12-20: **D may vary by 5% inside a valid patch** (at least 0.25). Confidence ≥ 0.7 and no texture
  limit, as in Phase 2.
- 2026-12-20: **save the focus side** (in front or behind) with the data, but don't give it to the
  network for now.
- 2026-12-20: **B is trained only as a residual over A**, without a from-scratch comparison. We have
  little data, and the curve already explains most of the behaviour. The price: we can't say how much
  starting from A helped.
- 2026-12-20: **network of 1–2M parameters.** A larger one memorizes about 100 training scenes more
  easily.
- Collection is **untiled**, following the Phase 3 decision. The tutorial page still says tiled.

## Results

| | |
| --- | --- |
| Training scenes (planned: 102 train, 18 validation) | pending |
| Valid patches, train / validation | pending |
| Time per BokehNet run, with measuring | pending (estimate: about 72 s) |
| What r − g(D) looks like | pending |
| Overfit test: passed? final loss | pending |
| λ chosen | pending |
| Validation error of D, A / B | pending |
| Closed loop on validation, median error in px: none / A / B | pending |

## Figures

- One collected scene: `runs/phase4/one_scene/` (pending)
- Overfit test: `reports/figures/phase4_overfit.png` (pending)
- Training curves and validation samples (pending)

## What surprised us

- **D = 100 is not useful here**, although the response curve reaches it: our scenes never ask for more
  than about D = 33, and runs spent above that teach B nothing we need.
- **Measuring could have cost more time than BokehNet.** Fitting 961 patches one by one took minutes per
  image on the laptop. Computing them together gives the same readings in 15 s.

## Open questions for Claude

- Do planes in front of and behind the focus blur differently? Phase 3 Step 4 will show it. If so, the
  saved focus side can become an input of the network.
- The tutorial's Phase 4 page still says tiled collection and 9 GPU-hours. Update it at Checkpoint 3.

## Choices made by Claude, open to change until the full set is rendered

- **Validation scenes:** numbers 3, 9 and 16 of every 20 (18 of the first 120). The number decides, so
  no scene changes side if we add more.
- **Asset pool:** train 60 textures, 46 models, 12 HDRIs; validation 14, 11 and 4. Meant to be enough
  for 240 scenes, in case the learning curve shows that more data helps.
- **Samples:** 512 per pixel, the default of the calibration scenes.
