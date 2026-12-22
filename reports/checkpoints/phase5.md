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

Not run yet.
