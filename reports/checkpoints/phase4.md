# Checkpoint 4

**Status: the code of Steps 2 (training scenes) and 3 (data collection) is written and tested on the
laptop. Step 3 has not run on BokehNet yet.**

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

**To check on the 6 trial scenes:** texture, highlights, range of depths, stray helper objects,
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

**What we see in the one-scene figure:** (to fill in)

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
- Collection is **untiled**, following the Phase 3 decision. The tutorial page still says tiled.

## Choices made by Claude, open to change until the full set is rendered

- **Validation scenes:** numbers 3, 9 and 16 of every 20 (18 of the first 120). The number decides, so
  no scene changes side if we add more.
- **Asset pool:** train 60 textures, 46 models, 12 HDRIs; validation 14, 11 and 4. Meant to be enough
  for 240 scenes, in case the learning curve shows that more data helps.
- **Samples:** 512 per pixel, the default of the calibration scenes.
