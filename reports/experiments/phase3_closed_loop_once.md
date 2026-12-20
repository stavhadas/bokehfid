# Experiment: one closed loop with Correction A

Phase 3, Step 3 · first run 2026-12-20 · scene `texture_00`, focus 1.5 m, f/1.8, seed 0 · data in
`runs/phase3/once/` · figures made by `scripts/reports/phase3_once_figures.py`.

**Status: complete. Decision (2026-12-20): switch to untiled, without the confirmation runs of
section 6. The sweep, the curve and Step 4 are run untiled.**

## Summary

- **The setup is right.** Blender's blur matches the blur we wanted on all five planes, to 0.1 px.
- **With tiles (the default), BokehNet mostly ignores the map here.** Correction A fixes one plane
  of five. Two stay sharp, and two get far too little blur at D = 10–13, where the Phase 2 curve
  looked reliable.
- **Tiling is the cause in this scene.** Without tiles, from the same maps, plane 4 goes from 2.9 to
  21.3 px (23.0 wanted). Both checks we fixed before the run are met.
- **Removing the tiles helps more than Correction A does.** Mean error: tiled 9.2 px, tiled with A
  7.2 px, untiled without any correction 3.0 px.
- **This touches the whole project.** Correction A needs the blur to depend on D. With tiles, it also
  depends on what else is in the tile.

## 1. What we ran

1. Each plane's depth and the lens give **r\***, the blur diameter a real lens would produce.
2. BokehNet rendered the scene twice, with the same seed: asking for D = r\*/2 ("no correction"),
   and for the D that Correction A reads off the inverted curve.
3. We measured the blur on both outputs and on Blender's render: 18 patches per plane, median of
   those with confidence ≥ 0.7.

## 2. Results (tiled)

| Plane | Depth | Side of focus | r\* | Blender | No correction (D) | Correction A (D) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.63 m | front | 36.2 | 36.2 | 29.8 (18.1) | **37.7** (20.8) |
| 1 | 1.25 m | front | 5.3 | 5.3 | 2.2 (2.6) | 2.3 (2.6) |
| 2 | 2.56 m | behind | 10.9 | 10.9 | 2.2 (5.4) | 2.2 (6.6) |
| 3 | 5.69 m | behind | 19.4 | 19.4 | 11.7 (9.7) | 12.6 (10.9) |
| 4 | 11.77 m | behind | 23.0 | 23.0 | 2.9 (11.5) | 7.1 (12.9) |

Blur in px. Plane 1's BokehNet readings are weak: only 2 and 1 of 18 patches passed. On all other
planes, all 18 passed.

| Error against r\*, 5 planes | No correction | Correction A |
| --- | --- | --- |
| median size | 7.7 px | 6.8 px |
| mean size | 9.2 px | 7.2 px |
| bias (mean, with sign) | −9.2 px | −6.6 px |

![Close-ups of the five planes](../figures/phase3_once/closeups_tiled.png)

## 3. What we learn

**Plane 0: A works.** The blur is close to what the curve predicts for both requests, and the
error falls from −6.4 to +1.5 px.

**Planes 1 and 2: the dead zone.** Below D = 8, BokehNet often leaves a region sharp. A can't fix
that, as expected. On plane 1 both methods even ask for the same D.

**Planes 3 and 4: the curve doesn't hold here.** For A's requests it predicts 19 and 23 px. We got
13 and 7. In the Phase 2 grids, every cell at D = 12 blurred by 15 px or more.

**We can't compare front and behind yet.** The only strongly blurred plane in front also has the
largest D. The map also has no sign, so it can't tell BokehNet which side a pixel is on.

**Our Step 1 forecast was too optimistic.** It predicted an average error of about 3.3 px with A,
and we got 7.2 px. It assumed that a real scene behaves like our probe grids.

## 4. Why? The tiling hypothesis

BokehNet cuts the image into overlapping 512 px tiles and denoises each one separately, with its own
piece of the map. **Our hypothesis: within each tile, BokehNet treats the lowest D as "in
focus", so a region blurs fully only if its tile also holds something sharper.**

![Requested D and measured blur per patch, with tile edges](../figures/phase3_once/patches_tiled.png)

What fits:
- **Plane 4.** Its tile holds only this plane (D = 12.9) and the background (15.5). Nothing is
  sharp, so the plane itself may be taken as in focus.
- **Plane 3.** The blur drops from about 16 to 11 px from left to right. The left part shares a
  tile with the nearly sharp plane 1 (D = 2.6). The right part shares one with plane 2 (D = 6.6).
- **Phase 2.** With D = 10 everywhere, tiled, brick boxes ranged from 2 to 10 px. Untiled, all were
  at 12–13 px.

What weakens it:
- It is one scene and one seed, and we formed the idea after seeing the result.
- Large D blurs well even in constant maps (D ≥ 30 in Phase 2), so it can't be the whole rule.
- Plane 4's texture was not among our four cards. It could be harder for BokehNet to blur.

## 5. Next: the untiled diagnostic

The same two runs, denoised in one piece. Every part of the image then sees the in-focus plane.

**What each result would mean, fixed before the run:**

| What we look at | Tiling is the likely cause if | Tiling is not the main cause if |
| --- | --- | --- |
| Plane 4, no correction (now 2.9 px) | about 15 px or more | below about 7 px |
| Plane 3, left against right (now 13.4 against 10.8 px, no correction) | about equal | a similar drop remains |

Anything in between counts as unclear. The limit of 7 px is there because untiled runs blur more in
general: 1.3–2.3 times in Phase 2. From 2.9 px, that alone could give up to about 7 px.

**This does not score Correction A.** Its curve was measured on tiled runs, so untiled it will ask
for the wrong D, probably too much.

```bash
python scripts/closed_loop_once.py --scene data/scenes/calib/texture_00 --config f1.5_N1.8 --seed 0 --untiled
```

### Results (untiled)

Same scene, seed and maps (checked: identical). Only the tiling changed.

| Plane | r\* | No correction: tiled → untiled (D) | Correction A: tiled → untiled (D) |
| --- | --- | --- | --- |
| 0 | 36.2 | 29.8 → 41.0 (18.1) | 37.7 → 50.5 (20.8) |
| 1 | 5.3 | 2.2 → 2.2 (2.6) | 2.3 → 2.2 (2.6) |
| 2 | 10.9 | 2.2 → 8.1 (5.4) | 2.2 → 11.8 (6.6) |
| 3 | 19.4 | 11.7 → 16.8 (9.7) | 12.6 → 20.5 (10.9) |
| 4 | 23.0 | 2.9 → 21.3 (11.5) | 7.1 → 25.2 (12.9) |

**Both checks say tiling is the cause:**

| Check (no correction) | Needed | Got |
| --- | --- | --- |
| Plane 4 | about 15 px or more | 21.3 px |
| Plane 3, left / middle / right | about equal | 16.9 / 16.6 / 16.7 px (tiled: 13.4 / 11.7 / 10.8) |

![Untiled: requested D and measured blur per patch](../figures/phase3_once/patches_untiled.png)

| Error against r\*, 5 planes | Tiled, none | Tiled, A | Untiled, none | Untiled, A (tiled curve) |
| --- | --- | --- | --- | --- |
| median size | 7.7 px | 6.8 px | 2.7 px | 2.2 px |
| mean size | 9.2 px | 7.2 px | 3.0 px | 4.3 px |
| bias | −9.2 px | −6.6 px | −1.1 px | +3.1 px |

**What else we see:**
- **Plane 4's texture is not the problem.** The same texture blurs well without tiles.
- **Plane 1 still stays sharp** (D = 2.6). A dead zone remains, but it seems to be smaller: plane 2 now
  blurs at D = 5.4.
- **Untiled BokehNet has its own error, and it changes with D.** r / 2D rises from 0.75 at D = 5.4 to
  1.13 at D = 18 and 1.22 at D = 21: too little blur at small D, too much at large D.
- **That error looks correctable.** Sorted by D, the blurs of the five planes rise steadily:

  | D | 2.6 | 5.4 | 6.6 | 9.7 | 10.9 | 11.5 | 12.9 | 18.1 | 20.8 |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | r (px) | 2.2 | 8.1 | 11.8 | 16.8 | 20.5 | 21.3 | 25.2 | 41.0 | 50.5 |

- **Correction A as it is doesn't fit here,** as expected. It was built for under-blur, so it pushes
  plane 0 from 41.0 to 50.5 px.
- **No visible artifacts** in either untiled output. Upstream warns about them near 1000 px, so we
  should keep looking.

**What stays open.** We showed *that* tiling causes the missing blur, not exactly *how*. "The lowest D
in the tile counts as in focus" is still a guess. It is also one scene, one lens and one seed.

## 6. The decision before Step 4: tiled or untiled?

| | For | Against |
| --- | --- | --- |
| **Keep tiled** | the default, so what users get; the curve exists | blur is not a function of D, so A has little to invert; results depend on where objects fall in the tiles |
| **Switch to untiled** | blur follows D, which A and B both need; 2× faster (57 against 116 s per run) | not the default at our size; the sweep must be repeated (40 runs, about 1 hour); possible artifacts in other images |

**Recommendation: switch to untiled, after a short confirmation.**

1. **Confirm on more scenes first** (about 30 minutes): the 4 texture scenes, 2 lens settings, no
   correction, tiled and untiled, seed 0 (16 runs). Two of them are already done.
2. **If it holds,** repeat the Phase 2 sweep untiled, fit a new curve, and choose its dead-zone
   option again.
3. **Then run Step 4** untiled, and keep "tiled, no correction" as a reference: it is what
   Genfocus does by default.

Tiled then isn't lost work. "The default tiling breaks the link between the map and the blur" becomes
one of the project's findings.
