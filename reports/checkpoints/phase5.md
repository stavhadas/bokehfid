# Checkpoint 5: evaluation protocol (written before the test scenes are opened)

> **Status 2026-12-22: committed before any test scene is opened.** Drafted by Claude from the Notion Phase 5 page and the
> students' answers of today; the three items that were open are settled in section 6 with defaults the students can
> still change **before** unlocking (a changed file must be committed again, and the scripts refuse to open the test folder
> while it has uncommitted changes). **Nothing runs on `data/scenes/test` until this file is committed.**

## 1. What we test

The 8 locked test scenes, rendered with realistic lenses that ask for blur up to 56 px (D up to about 33). **The results
hold for D ≤ about 33 only.** Stronger lenses are the optional Phase 6.

- **Configs (confirmed 2026-12-22):** focus {1.5, 4} m × N {1.8, 2.8}: `f1.5_N1.8`, `f1.5_N2.8`, `f4.0_N1.8`, `f4.0_N2.8`.
  The names must match the files on the cluster (check before unlocking; the folder stays closed until then).
- **Seeds:** {0, 1}. 8 scenes × 4 configs × 2 seeds = 64 runs per method.
- **Modes:** both, tiled (`tiled=True`) and untiled. Each mode has its own curve, A and B. They are never mixed.

## 2. Methods

| Mode | Methods (all shown) | "The A" in the success rule |
| --- | --- | --- |
| Untiled (4) | `none` (NAIVE_UNITS = "radius", D = r*/2); `A_card` (`response_texture_untiled_c.json`); `A_scene` (`response_texture_untiled_train_c.json`); `B` first form, reported as a negative result | `A_scene` |
| Tiled (5) | `none`; `A_card` (`response_texture_c.json`); `A_anchor` (card-curve A + 16 px window of D = 0 in each of the 9 tiles at the lowest r*); `A_tileaware` (`tile_model.json`); `B` on top of `A_tileaware` | `A_tileaware` |

- **Anchors only in `A_anchor`** (decided 2026-12-22). `A_tileaware` and B maps carry no anchor windows.
- **Tiled B** is added when Phase 4 delivers it; until then the tiled table has 4 methods and says so.
- Runs: untiled 256, tiled 320 (with B), about 15 GPU-hours for both.

## 3. Metrics

**Primary: blur-size error.** For each image, the median of |r − r*| in px over the valid texture patches; then the
mean over seeds, then over scenes. r is the ruler's reading of BokehNet's output (linear light), r* the thin-lens
diameter at 1024 px.

**A patch is valid** (decided 2026-12-22: the Phase 4 rules, so numbers compare with the validation loop;
`metrics.patch_table`, `correction_data.Thresholds`): 64 px patches every 32 px; ruler confidence ≥ 0.7 and the best fit
not at the end of the trial blurs (340 px); D = r*/2 varies inside the patch by at most 5% of its mean (at least 0.25);
and signed D over the patch plus half a blur width (2.9 px per unit of D) ranges over at most 10% of the patch's D (at
least 1 unit). Patches overlap, so they are not independent: the image is the unit that is averaged.

**Secondary:**
- relative error, the median of |r − r*| / r* over valid patches with r* ≥ 4 px (decided);
- signed bias, the mean of r − r* (positive = too much blur);
- LPIPS (alex), SSIM and PSNR against Blender's GT, in sRGB. **Reported twice (decided): masked to pixels with an
  object, and over the whole image.** The test scenes' background is an HDRI photo at infinite depth.

**Breakdowns:** front vs behind the focus plane (depth < focus is front); near focus (r* < 15 px, the dead zone) vs the
rest; per aperture; the three bands of wanted blur of Phases 3-4 (2-13, 13-30, 30-56 px); **highlights**.

**Highlights, apart from the primary metric** (BokehNet does not draw point lights as discs; Checkpoint 2): for each
emissive light the disc measured with `measure_disc`, against the expected `sqrt(coc² + sharp²)`. A light that the thin
lens blurs to at least twice its sharp size **should blur**; it counts as **blurred** if a disc of at least half the expected
size is found. Report the share blurred per method, next to the GT row. A limitation finding, not a size error.

**Anchor cost (`A_anchor` only):** PSNR and SSIM against GT, against the same run without the anchor windows. On
calibration anchors cost 0.2 dB of PSNR (27.80 against 27.97) while SSIM rose (0.846 against 0.799).

**Reference row:** the same blur-size measurement on Blender's GT. That is the best any method can score with our ruler.
On calibration the ruler read 0.1-0.5 px short, so zero is not expected.

## 4. Success (from the proposal)

1. The best A of each mode has at least 30% lower blur-size error than `none` (if the response deviates from identity).
2. LPIPS is not worse than `none`.
3. B is better than A (tiled; untiled B is already reported as negative).

Uncertainty: 95% bootstrap CI over the 8 scenes. With 8 scenes a believable claim needs the CI of the difference to exclude
0, or the effect to be larger than the seed noise (0.4-3 px in Phase 2).

## 5. What is fixed and what is not

- Thresholds above are **not changed after seeing the table.** If one must change, report both versions and say why.
- Test scenes are opened only through the evaluation scripts, with `UNLOCK_TEST=True`, after this file is committed.
- Seeds and configs are not chosen after looking at results.

## 6. Items that were open, now settled (defaults; change and recommit before unlocking if you disagree)

- **Background in the blur metric: counts.** Patches on the HDRI-photo background are valid patches when they pass the rules
  (they are real texture with a thin-lens target: r* of a point at infinity, at most about 26 px). Every row also keeps
  `front` / `behind` / `near_focus` breakdowns, and `background_share` records how much of the image has no object. If the
  background turns out to drive a result, report the object-only numbers as a second version and say why.
- **Lens names:** checked on the cluster on 22 December by listing each test scene's `meta.json` only (no images). All 8 scenes
  have the same six lens settings (f 1.5 and 4.0 m, N 1.8, 2.8 and 4.0). The first draft wrote `f4_N...`; the real names are
  `f4.0_N...`, corrected here. The four of section 1 are used; N = 4.0 is rendered but not evaluated. The evaluation script
  refuses to start if a scene lacks one of the four names.
- **If tiled B is not available in time:** the tiled table has the four methods that exist, and criterion 3 (B better than A)
  is reported as "not tested in tiled mode". Untiled B is already reported as a negative result. The project's conclusion then
  rests on criteria 1 and 2 for both modes.

## Results

### Untiled (22-23 December; Claude's draft for the students to check; tiled is still running)

Source: `runs/phase5/results.csv` (256 untiled runs: 8 scenes × 4 lenses × 2 seeds × 4 methods, plus 32 reference rows),
table `runs/phase5/phase5_table.md`. One-scene figure (`cafe_table`, f1.5 N1.8, seed 0): `reports/figures/phase5_once_untiled.png`.

| method | blur error px [95% CI over scenes] | vs none | bias px | LPIPS obj / whole | PSNR obj / whole |
| --- | --- | --- | --- | --- | --- |
| none | 2.28 [1.96, 2.60] | - | +2.50 | 0.096 / 0.090 | 32.1 / 31.1 |
| A, card curve | 1.61 [1.29, 1.93] | -30% [-39, -22] | +1.73 | 0.094 / 0.086 | 32.2 / 31.2 |
| **A, scene curve** | **0.89 [0.72, 1.09]** | **-61% [-67, -55]** | +0.51 | 0.097 / 0.086 | 32.4 / 31.4 |
| B (first form) | 1.57 [1.07, 2.08] | -31% [-52, -4] | -1.04 | 0.132 / 0.111 | 31.8 / 30.9 |
| Blender GT (the ruler's floor) | 0.08 | | | | |

By band of wanted blur (median |r - r*|, px; how many images have a patch there is in "What the numbers cover"):
2-13 px: none 1.24, scene-A 0.61; 13-30 px: 3.05, 1.54. Behind the focus: 2.32 / 0.89; in front: 1.96 / 1.33.
Per lens: f 1.5 m 3.62 / 1.19 (none / scene-A), f 4.0 m 0.95 / 0.60; N 1.8 3.06 / 1.12, N 2.8 1.51 / 0.66.

**What the numbers cover (read before quoting any of them).**
- Of about 370 valid patches per image, **23 are in front of the focus and 349 behind**. Near surfaces tilt in depth, so their patches fail
  the "D nearly constant" rule. The result is a statement about the blur **behind the focus plane**; the front-of-focus check
  the tiled analysis asked for is almost empty.
- **63% of the valid patches are the HDRI background** (15,175 of 24,181 over the untiled "none" runs). It has one constant r* (a point at
  infinity, about 26 px), which is the dense column in `reports/figures/phase5_scatter.png`, and "behind the focus" above is mostly that
  background. The protocol counted background patches (decided 22 December) and said to report an object-only version if it drove a result.
  It does not change the conclusion. Object patches only (mean over scenes of the per-scene mean, median |r - r*| in px): none 2.29,
  card-curve A 1.57 (-31%), scene-curve A 1.04 (-55%), B 1.62 (-29%). Background only (7 of 8 scenes have some): 2.45, 1.69, 1.00, 1.74.
  So the scene-curve A helps both on objects and on the background, a little more on the background. Every image has object
  patches (64 of 64) and 56 of 64 have background patches.
- The **30-56 px band has 1 patch per image on average, and any patch in only 6 of 64 images** (10 or more in 2). Its row
  (scene-A 2.48 against card-A 1.89) is **not evidence of anything** and must not be quoted. The test covers wanted blur up to
  about 30 px in practice.
- **Highlights (apart from blur size).** The test scenes call their lights `lights` (not `spheres`); the first full run missed them and
  `scripts/add_highlights.py` filled them in afterwards from the saved outputs. Of the lights the thin lens makes at least twice
  their sharp size, **Blender's own GT is measured as blurred for 97%** (the ceiling of the method; a few single lights fail), and
  BokehNet's outputs for **20% (none), 18% (card-curve A), 17% (scene-curve A) and 14% (B)**. BokehNet draws about one light in five as a
  blurred disc and leaves the rest sharp or erases them; neither correction changes that (it is a mean of per-run shares, no interval; the
  differences between none and the two A's are small). This confirms Checkpoint 2 on 8 real scenes: a correction of the map cannot make BokehNet
  draw discs. The "blurred" test counts a disc of at least half the expected size, so a light erased next to a bright background could be counted
  by mistake; that can only raise these shares.
- The 32 reference rows say the ruler reads Blender's own blur to 0.08 px here, so the errors above are BokehNet's, not the ruler's.

**The one-scene figure (Claude's two sentences, for the students to replace if they see it differently).** In the cake close-up
the scene-curve A looks closest to Blender's blur, with "none" and the card-curve A visibly softer, and B looks about as soft as the
card-curve A; the numbers agree (2.48 px for the scene-curve A against 7.09 for none, 5.68 for the card-curve A and 5.00 for B on this image),
while LPIPS hardly separates the methods (0.135 to 0.173). What the numbers cannot show is that in Blender's image the small
lights are bright discs, and in every BokehNet output they are gone, so highlights need their own row.

**Answers to Step 5 (untiled only).**
1. **Did A reduce the error, with CIs, and did it reach 30%?** Yes. The scene-curve A cuts the median blur error by 61% (CI -67 to -55%, over 8 scenes),
   well past the 30% mark. The card-curve A is at -30% (CI -39 to -22%): on the line, not clearly over it. It is better than none in every one of the 8 scenes.
2. **Did B beat A?** No. B (1.57 px) is worse than the scene-curve A (0.89 px) overall, and in 5 of 8 scenes (it is better in desk_with_lamp,
   kitchen_counter and living_room_corner). Its bias is -1.04 px: it under-blurs, as in the validation loop. Its LPIPS is worse than none (0.132 against 0.096). The
   negative result of Phase 4 holds on scenes it never saw. B's seed-to-seed spread is also larger (0.08 against 0.03 px).
3. **Closest to GT, and the advice to a user:** in untiled mode, the scene-curve A (0.89 px, the GT floor is 0.08). The advice depends on the tiled result.
4. **Image similarity:** nothing got worse for the two A's (LPIPS 0.094 and 0.097 against 0.096 object-only; PSNR up by 0.1-0.3 dB). B is worse on all three.
   Blur size improved by 61% while LPIPS did not move: the corrections change how much a region is blurred by a pixel or two, and LPIPS at this
   level mostly sees the shared sharpness of the scene.
5. **How close to GT:** 0.89 px against 0.08 px for GT: 61% of "none"'s error is gone, and about 0.8 px remains.
6. **Honest one sentence (untiled):** untiled BokehNet draws about 2.5 px too much blur, and a curve fitted on varied scenes removes
   most of it (2.28 to 0.89 px, -61%, in 8 scenes it never saw), while a content-aware B adds nothing over that curve.

**Not done / still open for untiled:** the front-of-focus and 30-56 px bands (too few patches to judge); the scatter figure
(needs `patches.npz` from the cluster); the students' check of the draft above.

### Tiled

Not run yet (the first job failed in the queue; resubmitted).
