# Checkpoint 4

**Status: Step 2 (training scenes) written and tried on the laptop; not yet rendered on the cluster.**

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

**To check on the 6 trial scenes:** texture, highlights, range of depths, stray helper objects,
missing textures (magenta), and grain. Grain matters because the ruler could take it for texture.

Run:

1. `python scripts/fetch_polyhaven.py` (where there is internet; about 3.4 GB of new files)
2. `bash jobs/render_train.sh 6`, then look at them in `notebooks/phase4_browse.ipynb`
3. `bash jobs/render_train.sh` for all 120

## Decisions we made

- 2026-12-20: **validation scenes have their own textures, models and HDRIs.** We pick λ and the best
  checkpoint on validation, and the test scenes hold only assets the network has never seen, so
  validation should ask the same question. The price is a probably higher validation error.

## Choices made by Claude, open to change until the full set is rendered

- **Validation scenes:** numbers 3, 9 and 16 of every 20 (18 of the first 120). The number decides, so
  no scene changes side if we add more.
- **Asset pool:** train 60 textures, 46 models, 12 HDRIs; validation 14, 11 and 4. Meant to be enough
  for 240 scenes, in case the learning curve shows that more data helps.
- **Samples:** 512 per pixel, the default of the calibration scenes.
