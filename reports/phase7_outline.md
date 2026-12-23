# Phase 7 outline (Claude's draft, 23 December, after Checkpoint 5; the Phase 5 numbers are final)

Source of the plan: the Notion Phase 7 page. The report is [paper.md](paper.md), which already covers Phases 1-4; Section 5.6 is the
Phase 5 part (both modes written). Every number below comes from a file named next to it.

## The story, three sentences (Step 1, students to rewrite)

1. **Measured.** BokehNet does not draw the blur its map asks for: with tiles the blur of a region depends on whether its 512 px tile holds
   something sharp, without tiles it draws about 2.5 px too much on realistic scenes (`reports/phase5_table.md`); point lights are almost never
   drawn as discs (about one in five, against 97% in Blender's picture).
2. **Corrected.** A curve fitted on varied scenes and applied to the map before BokehNet removes 61% of the untiled blur error on eight held-out
   scenes (2.28 to 0.89 px, interval -68 to -54%); networks that see the image added nothing beyond that curve. With tiles the plain model is
   worse (3.54 px), the tile-rule corrections improve it by 10-29% with intervals across 0, and only the forward model B is clearly better
   (2.25 px, -36% [-52, -16]), on the background photo (-32%) and not on objects (-6%).
3. **Why it matters.** A generative model's obedience to its condition can be measured against exact ground truth and partly repaired
   by changing the condition, without retraining; and an offline win (B, -18%) can disappear in the loop.

## Figures (Step 2): what exists, what is missing

| # | Figure | File | State |
| --- | --- | --- | --- |
| 1 | system diagram | to draw | missing |
| 2 | ruler validation | `phase1_ruler.png` | exists |
| 3 / 3b | response curves, tile rule, gap runs | `phase2_response.png`, `phase3_untiled_curve.png`, `tiled_rule.png`, `tiled_gap.png` | exist |
| 4 / 4c / 4d | closed loops (calibration, untiled validation, tiled corrections) | `phase3_closed_loop.png`, `phase3_val_loop.png`, `phase3_tiled_closed_loop.png`, `phase3_anchor_test.png`, `phase3_tile_model.png` | exist |
| 5 | what B adds | `phase4_val_samples.png` | exists |
| 6 | image grid (GT / none / A / B) | `phase5_grid.png`, `phase5_grid_tiled.png`; one scene each: `phase5_once_untiled.png`, `phase5_once_tiled.png` | exist |
| 7 | main table | `reports/phase5_table.md` | done, both modes |
| 7b | measured against wanted | `phase5_scatter.png`, `phase5_breakdown.png` | done, both modes |
| 8 | large D | Phase 6 | only if Phase 6 runs |
`scripts/make_figures.py` (one style, colours fixed per method, PDF and PNG) is not written yet.

## Slides (Step 4), 10 slides, with the number each needs

1. Title.  2. The question: asked 23 px, got 3 px (`paper.md` Figure 1).  3. The printer analogy: predistortion.  4. System diagram.
5. The Blender lab and the ruler: 0.08 px on Blender's own pictures (`phase5_table.md` reference row).
6. The response curve, the tile rule, and the lights that stay sharp.  7. Correction A per mode: untiled 2.28 to 0.89 px (-61%); tiled: the A's -10% to -29%, intervals across 0 (`phase5_table.md`).
8. Correction B: offline -18%, in the loop worse, on test 1.57 px against 0.89 untiled; tiled forward model 2.25 px (-36%), on the background only.
9. Results table and image grid.  10. Takeaways and limits: tests cover blur up to about 30 px, mostly behind the focus; 63% of valid patches are background.

## Open before it can be finished
- The students' read-through of the paper (Section 5.6) and `phase5.md`, which Claude drafted on 23 December.
- The exploratory looser-rule version of the blur metric, if the students want the front-of-focus and 30-56 px bands (optional).
- Checkpoint 4 and 5 Notion updates are done (23 December); Checkpoint 7 consistency review; `make_figures.py`; slides; README "how to reproduce".
