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

### Untiled (22-23 December; Claude's draft for the students to check)

Source: `runs/phase5/results.csv` (256 untiled runs: 8 scenes × 4 lenses × 2 seeds × 4 methods, plus 32 reference rows),
table `reports/phase5_table.md`. One-scene figure (`cafe_table`, f1.5 N1.8, seed 0): `reports/figures/phase5_once_untiled.png`.

*(The "vs none" intervals were recomputed on 23 December: they now resample scenes and recompute the change of the means, the same
number the table prints; before, they were an interval of the mean of per-scene percentages, which is pulled up by scenes whose
"none" error is small. The untiled values moved by 1-2 points. The blur-error intervals moved by 0.01 px from a new random draw.)*

| method | blur error px [95% CI over scenes] | vs none | bias px | LPIPS obj / whole | PSNR obj / whole |
| --- | --- | --- | --- | --- | --- |
| none | 2.28 [1.95, 2.60] | - | +2.50 | 0.096 / 0.090 | 32.1 / 31.1 |
| A, card curve | 1.61 [1.28, 1.92] | -30% [-39, -22] | +1.73 | 0.094 / 0.086 | 32.2 / 31.2 |
| **A, scene curve** | **0.89 [0.70, 1.10]** | **-61% [-68, -54]** | +0.51 | 0.097 / 0.086 | 32.4 / 31.4 |
| B (first form) | 1.57 [1.09, 2.10] | -31% [-53, -7] | -1.04 | 0.132 / 0.111 | 31.8 / 30.9 |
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

**Not done / still open for untiled:** the front-of-focus and 30-56 px bands (too few patches to judge); the students' check of the draft above.

### Tiled (23 December; Claude's draft for the students to check)

Source: the same `results.csv` (320 tiled runs: 8 scenes × 4 lenses × 2 seeds × 5 methods) and `reports/phase5_table.md`.
Tiled B is the forward model on the tile model (`runs/phase4/train/fwd_tiled_s0/best.pt`), inverted at use time; the run went
through the loader check against the tile model and the card curve, and all 64 runs finished (138 min). One-scene figure:
`reports/figures/phase5_once_tiled.png` (cafe_table, f1.5 N1.8, seed 0; B is not in it).

| method | blur error px [95% CI over scenes] | vs none | bias px | LPIPS obj / whole | PSNR obj / whole |
| --- | --- | --- | --- | --- | --- |
| none | 3.54 [2.54, 4.54] | - | -2.64 | 0.107 / 0.112 | 32.2 / 30.2 |
| A, card curve | 2.87 [2.36, 3.33] | -19% [-35, +13] | -0.37 | 0.119 / 0.110 | 31.3 / 30.1 |
| A, anchors | 2.51 [1.86, 3.15] | -29% [-54, +12] | +2.65 | 0.119 / 0.108 | 31.0 / 30.1 |
| A, tile-aware (the A of this mode) | 3.19 [2.39, 3.99] | -10% [-39, +42] | +1.87 | 0.124 / 0.113 | 30.8 / 30.0 |
| **B** | **2.25 [1.69, 2.89]** | **-36% [-52, -16]** | -0.14 | 0.109 / **0.100** | 31.4 / 30.3 |
| Blender GT (the ruler's floor) | 0.08 | | | | |

By band of wanted blur (median |r - r*|, px): 2-13 px: none 1.72, B 2.03 (none is best); 13-30 px: none 4.21, card A 4.58,
anchors 4.17, tile-aware 3.87, B 2.83 (B is best); 30-56 px: not evidence (same one patch per image as untiled: the patch set
depends on the wanted blur and the depth, not on the method). Front of focus (about 23 patches per image): none 1.22, B 1.73,
anchors 3.03; behind: none 3.65, B 2.26. Per lens: focus 1.5 m: none 5.41, B 3.22, anchors 3.72, card A 4.37, tile-aware 4.10;
focus 4 m: none 1.67, B 1.28, anchors 1.30, card A 1.37, **tile-aware 2.28 (worse than doing nothing)**. N 1.8: none 3.79, B 2.78;
N 2.8: 3.29, 1.72.

**What the numbers cover.**
- The patches are the same as untiled (379 valid per image, 23 in front of the focus, 63% HDRI background, a 30-56 px patch in only 6
  of 64 images), so the caveats of the untiled section hold here too.
- **The result depends on objects against background.** Object patches only (mean over scenes of the per-scene mean, median
  |r - r*| in px): none 2.20, card A 3.07, anchors 3.22, tile-aware 3.38, B 2.08. Background only: none 3.59, card A 2.91, anchors 2.68,
  tile-aware 3.21, B 2.44. On objects **none of the tiled corrections clearly helps**: B is -6% [-48, +57] and better than none in 3 of 8
  scenes; the three A's are worse than none (+39% to +53%). On the background B is -32% [-45, -12] (better in 6 of 7 scenes that
  have background patches), anchors -26% [-51, +18]. The overall -36% for B is therefore mostly a gain on the background, which
  holds 63% of the patches (the same object/background split gave no such difference untiled).
- **Per scene.** B is better than none in 6 of 8 scenes (by 25-73%), +58% in desk_with_lamp and +1% in kitchen_counter, where none
  already reads 1.5 px. The anchors and the tile-aware A are worse than none in desk_with_lamp (+172%, +239%) and kitchen_counter
  (+58%, +90%). B is better than the tile-aware A in all 8 scenes.
- **B against the other A's.** B against the tile-aware A: -29% [-42, -15]. B against anchors: -10% [-34, +30], not distinguishable.
- **Highlights (apart from blur size).** Lights blurred as discs, of those the thin lens blurs to at least twice their size: GT 97%;
  none 18%, card A 21%, anchors 16%, tile-aware 20%, B 19%. As untiled: about one light in five, whatever the map.
- **Anchor cost (the row the protocol asks for).** Anchors against the card curve, same seeds: whole-image PSNR -0.01 dB, SSIM +0.002;
  object pixels -0.36 dB and -0.002. A small cost, and the anchors do reduce the error (2.87 to 2.51 px), but they overshoot
  (bias +2.65 px, against -0.37 for the card curve).

**The one-scene figure (Claude's two sentences, for the students to replace if they see it differently).** On the cafe_table image
"none" is 10.8 px off, and its error map is saturated (10 px or more) over the whole wall; all three A's bring it down to 4.4-6.8
px, the card-curve A being the closest on this image, while LPIPS goes up from 0.120 to 0.141-0.208 (the tile-aware A worst), so here
the corrections trade a better blur size for a picture further from Blender's. B is not in this figure (the script draws it only untiled).
In the scatter figure the tile effect shows on real scenes: the background column at 26 px, one wanted blur, spreads over 10-35 px
measured for "none", depending on what else is in the tile.

**Answers to Step 5 (tiled).**
1. **Did A reduce the error, and did it reach 30%?** No. The tile-aware A (the A of this mode) is at -10% [-39, +42]; the best of the three,
   anchors, at -29% [-54, +12]; the card curve at -19% [-35, +13]. None reaches 30% and every interval includes 0. Each is better than
   none in 5 or 6 of the 8 scenes and clearly worse in two (desk_with_lamp, kitchen_counter). These two are scenes where BokehNet is already
   close, and the corrections overshoot (bias +1.9 to +2.7 px).
2. **Did B beat A?** Yes, against the A chosen for this mode: B is 29% better than the tile-aware A (CI -42 to -15%), in all 8 scenes.
   Against the anchors it is not distinguishable (-10% [-34, +30]). The Phase 4 caveat holds: B wins largely because the tile-aware A
   over-blurs. Against doing nothing B is -36% [-52, -16], but only because of the background (-6% on objects).
3. **Closest to GT, and the advice:** B (2.25 px against the GT floor 0.08), then anchors (2.51). If tiles must be used, use B, and expect
   the gain on large surfaces and walls, not on objects. If the image fits in memory untiled, **use untiled with the scene-curve A
   (0.89 px)**: tiled none is 3.54 px against 2.28 untiled, and the best tiled method (2.25) only matches untiled none.
4. **Image similarity:** B is the only correction that does not make the object pixels worse (LPIPS 0.109 against 0.107) and it improves the whole image (0.100
   against 0.112). The three A's raise LPIPS on objects by 0.012-0.017. Blur size and picture quality moved in opposite directions for the A's.
5. **How close to GT:** B leaves 2.25 px (0.08 for GT): 36% of the error is gone, about 2.2 px remains. Tiled B is at the level of untiled "none".
6. **Honest one sentence (tiled):** the plain tiled model draws 3.5 px of error, mostly too little blur; corrections that follow the tile rule
   do not clearly beat doing nothing on unseen scenes (-10% and -29%, intervals across 0), while the forward model B on top of the tile model
   removes 36% of it, almost all on the background.

**The success rule, both modes.**

| | untiled | tiled |
| --- | --- | --- |
| 1. best A at least 30% below none | **met**: scene-curve A -61% [-68, -54] | **not met**: tile-aware A -10% [-39, +42]; the best of the three, anchors, -29% [-54, +12] |
| 2. LPIPS not worse than none | **met**: 0.097 against 0.096 (object pixels) | **A: not met** (0.119-0.124 against 0.107); **B: met** (0.109, whole image 0.100 against 0.112) |
| 3. B better than A | not met (negative result: 1.57 against 0.89 px) | **met against the tile-aware A** (-29% [-42, -15], all 8 scenes); not distinguishable from anchors |

**The grid (`phase5_grid_tiled.png`; cafe_table, living_room_corner, workshop_bench; GT / none / tile-aware A / B; Claude's note).** At this size the three tiled outputs look alike, and a 1-3 px difference in blur is not visible by eye, so the numbers carry the result, not the pictures. What is visible: Blender's bright lights are discs, and in all three outputs they are small points or gone. **The untiled grid (`phase5_grid.png`, the same three scenes, GT / none / scene-curve A / B).** Same reading at this size: "none" and the scene-curve A
look like Blender's picture, and the lights are gone in all three outputs. B is the one that visibly differs: the cake top is sharper than
Blender's, and the books in the living_room_corner close-up are blurrier than Blender's. That agrees with its larger spread between scenes and
seeds (the means say it under-blurs, -1.04 px), and it is two crops, not a statistic.

**Not done / still open for tiled:** B in the one-scene figure (a few GPU-minutes; `evaluate_once.py` draws B only untiled); a check whether tiled B's gain on
the background rests on its training data (large surfaces and walls) or on the tile model.

### Conclusion, reflection answers, exit checklist and Checkpoint 5 (Claude's draft, 23 December, written because the students asked Claude to do the [You] steps; they should read and change it)

**The one-sentence conclusion.** On eight scenes it had never seen, BokehNet drew 2.5 px too much blur without tiles and 2.6 px too little with them; a curve fitted on varied scenes
removes 61% of the untiled error (2.28 to 0.89 px) and nothing we added on top of it helped, while with tiles the best correction, a forward model on the tile model,
removes 36% (3.54 to 2.25 px) mostly on the background photo, and no correction that only changes the map makes it draw a point light as a disc.

**Reflection questions.**
1. *If the improvement is real but small compared to the seed noise, how would you phrase the claim?* Give the size of the effect with its interval over scenes
   and the seed spread next to it, and claim only what exceeds both. Here the untiled scene-curve A (-1.4 px, seed spread 0.03 px) and tiled B (-1.3 px, seed spread 0.12 px)
   are well above the seed noise. The tiled A's (-0.4 to -1.0 px, seed spread 0.09-0.26 px, intervals across zero) are not, so we write "no clear improvement", not "a small improvement".
2. *Which result would most change your mind about BokehNet's usefulness as a "physical" camera tool?* The one that already does: about one light in five becomes a disc
   (Blender: 97%), whatever the map, so highlights, a large part of what makes bokeh look like bokeh, are outside what a map correction can do. Second, with tiles the same wanted
   blur is drawn anywhere between about 10 and 35 px depending on the rest of the tile, so a "physical" use needs the untiled mode or a correction. What would change our mind the other way:
   the same errors on real photographs (we tested only Blender scenes), or a correction that also fixes the lights.

**Phase 5 exit checklist.**
- [x] Protocol committed before unlocking (22 December, `reports/checkpoints/phase5.md` sections 1-6; the scripts refuse to open the test scenes otherwise).
- [x] `blur_size_error` written, with tests; it reproduces the untiled numbers from the patch files, and Blender's own pictures read 0.08 px.
- [x] One-scene figures inspected (untiled and tiled, 23 December).
- [x] Full table and figures: `reports/phase5_table.md`, `phase5_scatter.png`, `phase5_breakdown.png`, `phase5_grid.png`, `phase5_grid_tiled.png`, `phase5_once_untiled.png`, `phase5_once_tiled.png`.
- [x] Interpretation against the success criteria (above).
- [x] `phase5.md` committed (`e43e12c`), and the Checkpoint 5 prompt run (23 December).

**Checkpoint 5 report.**

```txt
RESULTS   reports/phase5_table.md (both modes, 8 scenes x 4 lenses x 2 seeds)
- success criteria: 1 untiled met (-61%) / tiled not met (-10%, anchors -29%, intervals across 0)
                    2 untiled met / tiled: A's not met on objects, B met
                    3 untiled not met (B 1.57 against 0.89 px) / tiled met against the tile-aware A (-29% [-42, -15]), not distinguishable from anchors
                    4 (the reference row) Blender's own pictures read 0.08 px
- one-sentence conclusion: see above
FIGURES   phase5_once_untiled.png, phase5_once_tiled.png, phase5_scatter.png, phase5_breakdown.png, phase5_grid.png, phase5_grid_tiled.png
SURPRISES / OPEN QUESTIONS
- the tiled corrections that passed on calibration scenes do not carry over to held-out scenes (anchor A -29%, tile-aware A -10%, intervals across 0)
- tiled B's gain is on the background photo (-32%), not on objects (-6%); the background is 63% of the valid patches
- the 30-56 px band holds about 1 patch per image (6 of 64 images) and the front of focus about 23 patches: both unreadable
- plain tiled BokehNet under-blurs by 2.6 px and untiled over-blurs by 2.5 px on the same scenes; tiling costs 55% more error
- the "vs none" interval was changed to a bootstrap of the change of the means (the first version was pulled up by two scenes with small baselines)
- the optional loose-rule metric (paper Section 5.6 callout) is not run; it is the one thing that could fill the near-surface bands
```
