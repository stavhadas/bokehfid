# Does the Model Draw the Blur We Ask For?

**Measuring and correcting the defocus response of a diffusion-based refocusing model**

*Authors: [names]*

## Abstract

Genfocus adds lens blur to a sharp photo with BokehNet, a 12-billion-parameter diffusion model steered by a
*defocus map* that says how much blur to draw at every pixel. The original work does not test whether the model
draws the amount it is asked for. We measure this against exact ground truth rendered in Blender, with a blur
"ruler" whose median error is 0.1% on textured surfaces, and we try to correct the model without retraining it,
by changing the map before it enters.

In its default *tiled* mode, BokehNet draws about 15% too little blur on texture, and small requests fall in a
dead zone where a region is either blurred or left sharp. More importantly, the blur of a region depends on what
else lies in the same 512 px tile: if the tile holds something nearly sharp, the region gets 105% of the wanted
blur; if not, 22%. A single inverse curve therefore cannot correct the tiled mode. A 16 px sharp spot in each of
the nine tiles is enough to make a flat card blur as asked, and we build two corrections on this idea, one that
adds such spots and one that models the tiles. On four calibration scenes both remove the planes that a plain
inverse curve leaves sharp, and the tile model cuts the typical error at 13–30 px from 6.6 to 2.9 px with almost
no bias, but every correction overshoots the nearest planes at 30–56 px, so none meets our pre-registered rule.

Without tiles, BokehNet draws 8–16% too much blur on flat cards and 17–27% too much on varied scenes. An inverse
curve fitted on varied training scenes cuts the typical error at 30–56 px of wanted blur from 10.9 to 3.75 px on
18 scenes it never saw. A small network that also sees the image predicts the requested map 18% better offline,
but loses to the curve in the closed loop, and a second network that models BokehNet in the forward direction
finds almost nothing to learn beyond the curve. Without tiles, once the map is known, the image adds almost
nothing to the blur. With tiles, a forward model built on the tile model meets our rule against the tile-aware correction on validation scenes (typical error at 13–30 px from 2.96 to 1.65 px), but it is mostly a recalibration of the tile model, and the plain map is still better at 2–13 and 30–56 px. Point lights are never turned into discs, whatever the map asks.

We then tested the corrections once, on eight realistic scenes that stayed locked until the end. Without tiles, the
curve fitted on varied scenes removes 61% of the blur error (2.28 to 0.89 px, interval −68 to −54%), and the network
that sees the image does not beat it. With tiles the plain model is worse (3.54 px), the three corrections built on the
tile rule improve it by 10 to 29% with intervals that include zero, and only the forward model B is clearly better
than doing nothing (−36%, 2.25 px); on object pixels alone it is not (−6%), so its gain is mostly on the background
photo. In every case about one point light in five is drawn as a disc, against 97% in Blender's picture.

## 1. Introduction

Ask BokehNet for a blur circle 23 px wide, and you may get 3 px (Figure 1).

![The question in one picture](figures/paper/question.png)

**Figure 1.** One textured plane, 11.8 m away, with the lens focused at 1.5 m. Left: the sharp input.
Middle: Blender's lens. Right: BokehNet, tiled and uncorrected, asked for the same blur.

This matters beyond photography. Generative models are steered by *conditions*: a text prompt, a depth map, a
mask. How well the output obeys the condition is hard to measure for text. A defocus map is different, because
it holds one number per pixel, so obedience can be measured in pixels.

**Our approach is predistortion.** Imagine a printer that prints every page 10% too small. You can repair the
printer, or you can send it an enlarged file. We do the second: BokehNet stays frozen, and we change the map
before it enters the model (Figure 2).

![The system](figures/paper/system.png)

**Figure 2.** The system. The scene's depth and a chosen lens give the blur we want, r\*. A correction module
turns r\* into the map D to ask for. BokehNet draws, and the ruler measures the result, r.

We study two kinds of correction. **Correction A** inverts a measured response curve and involves no learning.
**Correction B** is a small network that starts from A and also looks at the image.

**Contributions.**

1. A ruler for blur size on texture and on point lights, validated on renders with a known answer.
2. Response curves of BokehNet in both of its modes, tiled and untiled, and four ways in which it departs from a
   lens: a gain error, a dead zone, point lights, and the dependence on tile content.
3. A tile rule that explains the tiled failures, and two corrections built on it: sharp anchor spots, and a
   correction that models the tiles.
4. For the untiled mode, an inverse curve fitted on varied scenes that roughly halves the error at large blurs on
   unseen scenes.
5. A negative result for learned correction: two networks that see the image do not beat the curve without tiles,
   and an explanation of why.

**Three symbols are used throughout:**

| Symbol | Meaning | Unit |
| --- | --- | --- |
| r\* | the blur we want: the diameter of the blur disc | px, in a 1024 × 1024 image |
| D | the value we put in the defocus map | Genfocus units, 0 to 100 |
| r | the blur we measure in the output: also a diameter | px |

## 2. Related work

**Generative refocusing.** Genfocus [1] first restores a sharp image, then draws new blur with BokehNet. Its
evaluation covers how realistic the result looks, and whether asking for more blur gives more blur. It does not
check the amount. AnyBokeh [2] is concurrent work on physics-guided blur editing.

**Classical blur rendering.** The thin-lens blur model goes back to Potmesil and Chakravarty [3]. BokehMe [4]
combines a classical renderer with a neural one. It is the simulator behind Genfocus's training data, so its
definition of the blur value tells us what the units of D should mean.

**The generator and its control.** BokehNet builds on FLUX.1-dev [5], a model trained with flow matching [6]. It
is specialised with LoRA [7] and receives its conditions as in OminiControl [8].

**What is different here.** As far as we know, nobody has measured the blur size such a model draws against the
size it was asked for. We also correct the model through its condition. Retraining it is not an option, because
the Genfocus training code is not released.

## 3. Background

### 3.1 Thin lens: how much blur is correct?

A lens collects a cone of light from each point and bends it back together. If the point lies on the focus plane,
the cone closes exactly on the sensor. Otherwise the sensor cuts the cone where it is still open, and the point
becomes a disc (Figure 3), the *circle of confusion*. Its diameter is our measure of blur.

![Light cones](figures/paper/lens.png)

**Figure 3.** Why out-of-focus points become discs (not to scale).

For focal length f, f-number N, focus distance S₁ and object distance S₂, the diameter is

$$
r^* = K \cdot \left| \frac{1}{S_1} - \frac{1}{S_2} \right|, \qquad K = \frac{f^2}{N \cdot \text{pixel size}}
$$

**Blur is linear in 1/distance, not in distance.** Objects close to the camera blur quickly, while far objects
level off (Figure 4). With f = 50 mm, f/1.8 and a 36 mm sensor, K is 39.5 px·m. Focused at 1.5 m, an object at
infinity gets 26.3 px, and an object at 0.5 m gets 52.7 px.

![Blur against distance](figures/paper/blur_vs_depth.png)

**Figure 4.** Wanted blur for a lens focused at 1.5 m. The same curves become straight lines when drawn against
1/distance.

The textbook formula has an extra factor S₁/(S₁ − f), because a real camera moves its sensor to focus. Blender
does not. At 1.5 m the difference is 3.4%. Blender is our ground truth, so we follow Blender.

### 3.2 BokehNet: how the map enters the model

**Generation.** A flow-matching model starts from random noise and moves it towards an image in small steps, 28
in our case. The random *seed* fixes the starting noise. The same seed and inputs give the same image, and other
seeds show how much the output varies.

**Conditioning.** FLUX.1-dev is a general text-to-image model, and BokehNet is a LoRA add-on to it. The sharp
image and the defocus map are both encoded into *tokens*, each covering 16 × 16 px (Figure 5). The transformer
reads these tokens next to those of the image it is generating. So the map is treated like a picture, and
nothing in this design guarantees that a value of 20 gives a blur of a fixed size.

![How BokehNet works](figures/paper/bokehnet.png)

**Figure 5.** BokehNet's inputs and output. In the map, brighter means more blur.

**From depth to map.** Genfocus computes

$$
D = \left| K_G \cdot \left( \frac{1}{\text{depth}} - \frac{1}{\text{focus depth}} \right) \right|
$$

where K_G sets the blur strength, then divides D by 100 and clips it to 0–1. A request above 100 is silently
cut, and the absolute value removes the sign, so the map cannot say whether a pixel lies in front of or behind
the focus plane.

**Units.** The Genfocus code does not say whether D is a radius or a diameter. In BokehMe it is a disc *radius*,
and our measurements agree (Section 5.1). So to get a diameter r\*, a user should ask for **D = r\*/2**. We call
this "no correction"; a perfectly obedient model would give r = 2D.

**Tiling.** At 1024 px, Genfocus by default cuts the image into 9 overlapping tiles of 512 px, which start at
0, 448 and 512 px along each axis. At every step it denoises each tile separately and blends them with Gaussian
weights. A tile sees only its own piece of the map (Figure 6). We call this the *tiled* mode, and denoising the
whole image at once the *untiled* mode.

![The nine tiles](figures/paper/tiles.png)

**Figure 6.** A map of five planes, and what each tile sees of it. Only the left tiles of the two lower rows
contain plane 1, which is almost in focus. The top-left tile holds only plane 4 and background.

### 3.3 Fitting a curve and reading it backwards

The *response curve* g answers "if I ask for D, how much blur do I get?": r = g(D). We fit it with **isotonic
regression**, which assumes only that more D never gives less blur: wherever neighbouring averages go down, it
replaces them with their shared mean (Figure 7).

![Isotonic regression step by step](figures/phase2_step5_concepts/03_pava_steps.png)

**Figure 7.** Isotonic regression on toy data: pool neighbours that go down until none are left.

**Predistortion** uses the curve backwards. To get r\*, find r\* on the vertical axis and read off the D that
produces it: D = g⁻¹(r\*). Figure 8 shows this for 20 px. Without correction we ask for D = 10 and get about
17.5 px. The curve says that D = 11.2 gives 20 px, so we ask for 11.2.

![Predistortion](figures/paper/predistortion.png)

**Figure 8.** Correction A on the measured tiled curve.

This works only where the curve rises, and only if blur really is a function of D. The second condition turned
out to be the harder one.

## 4. Method

### 4.1 Data

All scenes are made in Blender from free CC0 assets, so depth and correct blur are known exactly. Three groups
never mix:

| Group | Content | Used for |
| --- | --- | --- |
| Calibration | 3 point-light boards, 4 scenes of textured planes, 4 full-frame texture cards | the ruler, the curves, Correction A |
| Training | 120 random scenes: 102 train, 18 validation | the scene-curve A, Correction B |
| Test | 8 realistic scenes | held out, not used in this paper |

![Example scenes](figures/paper/data.png)

**Figure 9.** Calibration and training scenes. The dots of the point boards are enlarged here, to stay visible.

**Training scenes** have 5 to 10 objects, up to about 15 m away: about half detailed models and half simple
textured shapes, with varied walls, floors and light. They are collages rather than rooms, because what matters
is variety in texture and depth. Validation scenes use their own textures, models and lighting. Each scene is
seen by two random cameras focused on a visible surface, giving 240 BokehNet runs per mode.

**Range.** Our lenses produce at most 56 px of blur, which needs D ≤ 25 untiled and D ≤ 33 tiled. All
corrections are fitted and judged in this range.

### 4.2 The ruler: reading a blur size off an image

BokehNet returns an image, not a number. On texture there is no disc to measure, so we ask an indirect question:
*which disc blur turns the sharp input into this output?*

1. Blur the sharp image with discs of many diameters, from 0 to 220 px.
2. Compare each result with BokehNet's output inside a small box, after fitting a brightness gain and offset per
   colour channel, so that a small colour shift does not count as blur.
3. The diameter with the smallest error is r (Figure 10).

![The ruler at work](figures/paper/ruler.png)

**Figure 10.** A real reading (bark, D = 8, tiled). The trial of 16.4 px looks like BokehNet's output, and the
error curve has its minimum there.

**Confidence** tells us whether to trust a reading:

$$
\text{confidence} = 1 - \frac{\text{smallest error}}{\text{median error over all trials}}
$$

A deep, clear dip gives a value near 1; a box without texture gives a value near 0. We keep readings with a
confidence of at least 0.7. If the best trial is the largest one, the box has been blurred flat and the reading
is recorded as unmeasurable. All comparisons are made in *linear light*, because blur averages light, while PNG
files store brightness on a curve made for human vision. For point lights the ruler counts the pixels brighter
than half the disc's level, and converts that area into a diameter.

**Validation.** On Blender's own lens renders, where the formula gives the answer, the median error for blurs of
4 px and more is **0.1% on texture** and **2.9% on points** (Figure 11). Below about 1.4 px the ruler cannot tell
blur from sharpness.

![Ruler validation](figures/phase1_ruler.png)

**Figure 11.** 3,768 measurements on Blender renders. Left: measured against expected. Right: relative error.
The points at −50% are blurs of about 1.4 px or less, which read as zero.

**Patches in scenes.** In realistic scenes we measure r in 64 px patches on a 31 × 31 grid. A patch is *valid*
if its confidence is at least 0.7, its best trial is not at the end of the range, D varies inside it by at most
5% of its mean (or 0.25), and D is also almost constant around it as far as its own blur reaches (within 10% of
its D, or 1 unit). The last condition, the *disc rule*, removes patches near depth edges, where a wide blur mixes
two depths and no single disc fits. In simulation, patches that pass were typically within 1 px up to D = 33.

### 4.3 Probing the response

To measure the curve we ignore depth and design the maps ourselves, so that one image tests several values of D
(Figure 12).

![A probe run](figures/phase2_probe_round1/card_sheet.png)

**Figure 12.** One probe run on bark (tiled). Each cell of the map asks for its own D. Labels: "requested D /
measured r".

**Grid maps** have 3 × 3 cells with D between 0 and 40; we measure only the central 101 px of each cell, because
a strong neighbour's blur can spill up to about 100 px across the border. **Constant maps** ask for one D
everywhere, between 50 and 100, and allow boxes of 261 px, which large blurs need (Figure 13).

![Grid and constant maps](figures/phase2_sweep/map_types.png)

**Figure 13.** The two map types. The ruler measures inside the yellow boxes.

The tiled sweep has 50 runs on 4 textures (bark, brick, cobblestone, denim): 2 grid layouts × 3 seeds and 4
constant maps each, plus tiled/untiled comparisons on two textures. The layout decides which cell gets which D;
the seed decides only BokehNet's noise, so we average the seeds of one layout first. After the confidence rule,
287 of 349 readings remain, giving 160 averaged cells. The untiled sweep repeats the same maps without tiles
(40 runs).

### 4.4 Correction A

**Four inversion choices**, all fixed before any corrected output was seen:

**1. Which curve in the dead zone?** Below D = 8 some regions blur and others stay sharp (Section 5.1), and 43%
of the plane–lens combinations in our calibration scenes want a blur in this range. We compared three curves
(Figure 14): **a** uses only D ≥ 8; **b** averages blurred and sharp regions; **c** uses only the regions that
did blur.

![The three options](figures/phase3_step1_options.png)

**Figure 14.** Left: what each option asks for. Right: the measured cells behind it, in two groups.

Suppose we want 6 px:

| Option | asks for D | if the region blurs | if it stays sharp |
| --- | --- | --- | --- |
| no correction | 3.0 | about 6 px | 2–3 px |
| a | 8.0 | about 13 px, twice too much | rare |
| b | 5.2 | about 9 px, too much | 2–3 px |
| **c (chosen)** | 3.1 | about 6 px, correct | 2–3 px |

Option b is right on average, but no region looks like the average. Option c gives the right size whenever
BokehNet blurs at all. Fitted on three textures and scored on the fourth, the expected error over all 102 cases
was 3.68 px without correction, 6.90 px for a, 3.39 px for b and 3.28 px for c. This rules out a but does not
separate b from c; we chose c because it keeps "wrong size", which A can fix, apart from "no blur at all", which
A cannot.

**2. Isotonic curve or line?** On held-out textures they tie (3.28 against 3.30 px). We use the isotonic curve,
because the line misses the shape at larger blurs. **3. Flat steps:** where several D give the same r, we take
the middle D. **4. Unreachable blurs:** above the top of the curve we ask for D = 100; below the blur BokehNet
leaves even at D = 0 (2.2 px tiled), we ask for 0.

![Curve and inverse](figures/phase3_inverse.png)

**Figure 15.** The tiled curve c, and Correction A as its mirror image.

**Two curves to invert.** The **card-curve A** inverts the curve measured on the texture cards (Section 4.3),
separately for each mode. Because the untiled mode blurs varied scenes more than flat cards (Section 5.3), we
also fitted an untiled **scene-curve A** on the valid patches of the 102 train scenes, with the same four
choices. One extra choice is how to count the data, since a run may hold anything from a few patches to
hundreds. Counting each run equally in every 1-unit bin of D was biased at small blurs in a 5-fold
cross-validation on the train split (2.27 px of typical error at 2–13 px, against 1.38 for the card-curve A):
runs with few patches in a bin are mostly small objects and edges, where readings run high. Counting **each
patch equally**, with every bin reduced to its median, gave 1.22 px, and we used it (Figure 16).

![The scene curve](figures/phase3_refit_curve.png)

**Figure 16.** The untiled curve fitted on the training scenes, against the card curve.

**Evaluation in a closed loop.** We use BokehNet like a camera: compute r\* from depth and a lens, build the map
with a correction, run BokehNet, and measure r in the valid patches (Figure 2). For each run we take the median
|r − r\*| of its patches, and report the median over runs (the *typical error*) and the signed mean (the
*bias*), in three bands of wanted blur: 2–13, 13–30 and 30–56 px. Only patches valid in every method's output
are compared. Before each loop we fixed a success rule: a new correction must have a smaller typical error at
13–30 and 30–56 px than its reference, a bias closer to zero in those bands, and be no more than 0.3 px worse at
2–13 px.

### 4.5 Correcting the tiled mode

The tile rule (Section 5.2) says that a region blurs correctly only if its tile also holds something nearly
sharp. We built two corrections on it.

**Anchor A** gives every tile something sharp. In each of the 9 tiles it sets a square window to D = 0, placed
where the wanted blur in that tile is lowest, so that a sharp spot is least wrong there. Elsewhere it uses the
tiled card-curve A. The window size was chosen by a rule fixed before the test: the smallest size at which, on a
flat card asking for D = 12 everywhere, at least 90% of the patches away from the windows blur, with a median
within 15% of the curve.

**Tile-aware A** leaves the image alone and models the rule instead. For each pixel let q be the lowest D in its
tiles (the blended 2nd percentile of 8 px cell means) divided by its own D. We fit one isotonic curve for each
band of q (below 0.3, 0.3–0.7 and 0.7–1.1) on all tiled calibration readings, and mix neighbouring bands linearly
in q. Inverting this model is a loop, because changing D changes each tile's lowest D. Taking q from the previous
round oscillates: a pixel with a large D looks as if it sat in a sharp tile and overshoots. Our solver instead
holds each tile's lowest D fixed while solving every pixel's D with q inside the solve, then updates the tiles,
and stops when no pixel moves by more than 0.05.

### 4.6 Correction B: a network that sees the image

**Why a network?** A gives the same answer for every image. If BokehNet's error depends on texture or on the
surroundings, only a module that sees them can fix it. We cannot train through BokehNet, because it is too large
and the ruler is not differentiable. Instead we collect pairs of "asked for D, got r" on the training scenes
(untiled, 204 train and 36 validation runs; 76,163 and 10,867 valid patches).

**First form: an inverse network.** Trained backwards: given the measured r and the image, guess the D that
caused it. In use, it gets the wanted blur instead (Figure 17). It predicts only a change to A:

$$
\hat{D} = g^{-1}(r) + \text{U-Net}(r, \text{image})
$$

![Learning the inverse](figures/paper/learn_inverse.png)

**Figure 17.** Collecting data, training and using the first form of Correction B.

The U-Net (1–2M parameters) works at 256 × 256 (Figure 18). Its last layer starts at zero, so B starts equal to
A. The loss is the weighted error of D̂ over the middle 8 × 8 map pixels of every valid patch, plus a smoothness
term:

$$
L = \text{mean}\left( |\hat{D} - D| \cdot \frac{8}{\max(D, 8)} \right) + \lambda \cdot \text{TV}(\hat{D})
$$

Up to D = 8 the weight is 1; above it, being 10% off costs the same at every D. λ was chosen from 0, 0.01 and 0.1
on the validation scenes.

![The network](figures/paper/unet.png)

**Figure 18.** The first form of Correction B: a U-Net whose output is added to Correction A.

**Second form: a forward model.** It learns the direction BokehNet goes: the blur for a given map and image,
r̂ = g(D) + δ(D, image), with the loss |r̂ − r| · 16 / max(r, 16). The noise of the measurement is then in the
target, so the network estimates the mean blur for a given D. In use it is inverted numerically, starting from
A's map with damped Newton steps. It adds only a smooth correction to A's full-size map, so depth edges stay
sharp, and the correction is capped at 25% of A's D (at least 1 unit). An untrained model gives exactly A.

The scene-curve A is the base of both forms, and both are judged against it with the rule of Section 4.4.

## 5. Experiments

### 5.1 The response curve

#### Tiled: about 15% too little blur

**BokehNet follows its map on texture, but draws less than it was asked for** (Figures 19 and 20).

![The response curve](figures/phase2_response.png)

**Figure 19.** Top: measured blur against requested D, tiled. The dotted line is perfect obedience. Middle: the
share of regions that blurred. Bottom: the spread over 3 seeds.

| D | 8 | 12 | 20 | 30 | 40 | 50 | 65 | 80 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r (px) | 13.2 | 21.8 | 34.7 | 51.7 | 65.8 | 92.7 | 111.8 | 129.8 | 165.5 |
| r / 2D | 0.82 | 0.91 | 0.87 | 0.86 | 0.82 | 0.93 | 0.86 | 0.81 | 0.83 |

- **D is a radius.** From D = 8 up, the measured r is much closer to 2D than to D.
- **The gain is too low.** A fitted line gives r = 1.70·D + 0.3 (R² = 0.975), so the model draws about 85% of
  the requested blur, and there is no ceiling up to D = 100.
- **The error is systematic.** The median spread between seeds is 0.63 px, while the shortfall is 5 px at D = 20
  and 14 px at D = 40.
- **Texture matters a little.** Cobblestone lies about 5 px above the shared curve and bark about 5 px below.
- **Map type matters a little.** At the same D, constant maps give about 8% more blur than grid maps.

![One texture as D grows](figures/paper/texture_strip.png)

**Figure 20.** The centre of the bark card under constant maps (tiled, seed 0). At D = 10, a request for 20 px,
the bark stays almost sharp. At D = 100 it is too flat to measure.

**The dead zone: small requests are all or nothing.** Below D = 8 the readings do not scatter around a curve.
They form two groups: regions blurred to roughly 2D, and regions left sharp at about 2 px (Figure 21). The same
patch of bark asking for D = 4 is blurred to 7.3 px in one map and left sharp in another, where only the other
eight cells differ (Figure 22). A logistic fit gives a 50% chance of blurring at D ≈ 4.3 and 95% at D ≈ 9.6.

![Low D readings](figures/phase2_sweep/low_D_cells.png)

**Figure 21.** Each dot is one cell, with its spread over 3 seeds. The short bars show that the split is not
random noise.

![Same cell, two maps](figures/phase2_sweep/low_D_context.png)

**Figure 22.** The top-left cell asks for D = 4 in both images. Labels: "requested D / measured r".

**Point lights are sharp or erased, never a disc.** On lights of 2.5, 8 and 16 px, on black and on dark grey,
BokehNet never drew the disc a lens would make (Figures 23 and 24). Survivors grew by at most 8 px, where a lens
would add 46 px. On black, the 2.5 and 8 px lights all disappear from D = 6 up. With D = 8 everywhere, 29 of 38
small lights pass through at 2.3 px, where a lens would give about 16 px. On a flat grey background, BokehNet
also prints the map itself as brightness (Figure 25).

![Growth and survival of lights](figures/phase2_probe_round2/points_growth_survival.png)

**Figure 23.** Left: how much the surviving lights grew, against what a lens would do. Right: how many lights
were still there.

![Close-ups of lights](figures/phase2_probe_round2/board_16px_black_regions.png)

**Figure 24.** Lights of 16 px on black, sorted by D. In windows marked "failed" the light is gone, and only
amplified background remains.

![The map printed as brightness](figures/phase2_probe_round2/board_16px_grey_sheet.png)

**Figure 25.** Lights on grey. The cells of the map (top right) appear in the output (bottom left).

Bright highlights are what makes bokeh recognisable, and no map we tried produces them. This is a limit of any
correction that only changes the map, so the rest of the paper uses texture only.

#### Untiled: about 8 to 16% too much blur

Without tiles, the error changes sign: from D = 8 to 30 the model draws 8–16% too much blur. The dead zone almost
disappears (50% of regions blur at D ≈ 1.2, against 4.3 tiled). Above D = 50 the curve is a rough guide, and at
D = 100 no reading passed the confidence rule, so the untiled curve ends at D = 80 (Figure 26).

![The untiled curve](figures/phase3_untiled_curve.png)

**Figure 26.** The untiled response curve against the tiled one. Right: the range our lenses need.

| D | 2 | 4 | 8 | 12 | 20 | 30 | 40 | 50 | 65 | 80 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tiled, r (px) | 4.5 | 7.2 | 13.2 | 21.8 | 34.7 | 51.7 | 65.8 | 92.7 | 111.8 | 129.8 |
| untiled, r (px) | 4.9 | 9.1 | 18.6 | 25.8 | 43.1 | 68.2 | 80.0 | 133.9 | 167.4 | 209.2 |
| tiled, r / 2D | 1.12 | 0.90 | 0.82 | 0.91 | 0.87 | 0.86 | 0.82 | 0.93 | 0.86 | 0.81 |
| untiled, r / 2D | 1.21 | 1.14 | 1.16 | 1.08 | 1.08 | 1.14 | 1.00 | 1.34 | 1.29 | 1.31 |

Both curves use only regions that blurred. The jump between D = 40 and 50 comes mostly from the change from grid
to constant maps, outside the range our lenses need. With D = 10 everywhere on brick, tiled boxes ranged from 2 to
10 px, while untiled boxes were all 12 to 13 px (Figure 27).

![D = 10 everywhere](figures/phase2_sweep/const10_tiling.png)

**Figure 27.** Brick with D = 10 everywhere. Left: tiled, almost unchanged. Right: untiled, evenly blurred.

### 5.2 The tile rule

**A first scene.** One scene of five textured planes, focused at 1.5 m with f/1.8 (Blender's render matched r\*
within 0.1 px on all planes). With tiles, the tiled card-curve A lowered the mean error only from 9.2 to 7.2 px,
although the probe data predicted about 3.3 px. Plane 4 wanted 23 px and got 7; plane 3 lost blur from left to
right as it passed into another tile (Figure 28).

![Tiled result](figures/phase3_once/patches_tiled.png)

**Figure 28.** Correction A, tiled. Left: the request, with tile edges. Right: measured blur per patch.

The tile covering plane 4 holds only that plane and background, so nothing in it is sharp. We guessed that
BokehNet takes the lowest D *in each tile* as "in focus", and tested this by running the same maps without
tiles, with what would count as evidence written down beforehand:

| Check (no correction) | Tiling is the cause if | Tiled | Untiled |
| --- | --- | --- | --- |
| Plane 4 (wants 23.0 px) | about 15 px or more | 2.9 px | **21.3 px** |
| Plane 3, left / middle / right | about equal | 13.4 / 11.7 / 10.8 px | **16.9 / 16.6 / 16.7 px** |

Both checks point to tiling. Without tiles and without any correction the mean error was 3.0 px (Figure 29).

![Untiled result](figures/phase3_once/patches_untiled.png)

**Figure 29.** The same request without tiles. Planes 2, 3 and 4 are now close to what we want.

**The rule on four scenes.** On 4 scenes × 6 lens settings (96 of 102 planes measured; Blender matched r\* with a
median error of 0.02 px), tiled blur follows a rule (Figure 30). If a tile also holds something nearly in focus,
planes get 105% of the wanted blur; if nothing in it is sharp, 22%. Planes behind the focus, which more often sit
in tiles of background, lost much more blur than planes in front: 11.6 against 3.6 px on average, for wanted
blurs of 13–26 px. The probe maps of Section 4.3 show the same pattern. Predicted on held-out scenes, one curve can
at best lower the mean error from 4.5 to about 3.4 px, while a curve that also knows the lowest D of the tile could
reach about 2.1 px.

![Blur by tile content](figures/tiled_rule.png)

**Figure 30.** Left: tiled blur, by what else is in the tile. Right: the error each correction would leave at best.

**Constant maps: nothing sharp anywhere.** With one D everywhere, tiled blur starts late (Figure 31). From D = 15
up the model gives 80–95% of the perfect blur on both textures. At D = 12 the same request gives sharp parts
(2–3 px) and blurred parts (15–18 px) in one image. So blurs below about 20 px cannot be requested reliably in a
tile with nothing sharp, and in our scenes 20 of the 25 planes in such tiles want less than that.

| D everywhere | Perfect | Bark: range (median) | Brick: range (median) |
| --- | --- | --- | --- |
| 10 | 20 px | 2–8 px (6) | 2–10 px (6) |
| 12 | 24 px | 2–15 px (8) | 3–18 px (13) |
| 15 | 30 px | 20–27 px (24) | 24–26 px (25) |
| 18 | 36 px | 28–34 px (31) | 31–34 px (32) |
| 22 | 44 px | 36–43 px (41) | 40–44 px (42) |
| 30 | 60 px | 53–60 px (57) | 53–59 px (56) |

![Tiled constant maps](figures/tiled_gap.png)

**Figure 31.** One D everywhere, tiled. Each dot is one region.

### 5.3 Correction A without tiles

**Calibration scenes.** On the 4 scenes × 6 lens settings, untiled BokehNet without correction already had a mean
error of 1.49 px (median 0.99, bias +0.73), against 4.48 px tiled. The untiled card-curve A lowered the mean error
to 1.22 px and the bias to −0.16 px, mostly at large blurs (Figure 32):

| Wanted blur | Planes | Median error, none → card-curve A | Bias, none → card-curve A |
| --- | --- | --- | --- |
| 2–13 px | 42 | 0.77 → 0.77 px | −0.26 → −0.21 px |
| 13–30 px | 28 | 1.04 → 0.79 px | +0.63 → −0.51 px |
| 30–56 px | 12 | 3.29 → 2.29 px | +3.82 → −0.78 px |

![Calibration closed loop](figures/phase3_closed_loop.png)

**Figure 32.** Wanted against measured blur on the calibration scenes, one mark per plane and lens setting.

**Varied scenes blur more.** On the 240 uncorrected runs of the training scenes, untiled BokehNet drew 17–27%
more blur than wanted, well above the card curve (Figure 33):

| Wanted blur | r / r\*, calibration scenes | r / r\*, training scenes | Typical error, training scenes |
| --- | --- | --- | --- |
| 2–13 px | 1.00 | 1.27 | 1.8 px |
| 13–30 px | 1.03 | 1.17 | 3.7 px |
| 30–56 px | 1.08 | 1.23 | 9.2 px |

![Untiled BokehNet on the training scenes](figures/untiled_training_scenes.png)

**Figure 33.** Untiled, no correction. Most training scenes lie above the dotted line and above the card curve.

In simulations with known blur, the ruler was off by only about 1 px on such patches, so the excess is BokehNet's.

**The scene-curve A on unseen scenes.** We ran the 18 validation scenes, two cameras each, with the card-curve A
and the scene-curve A. A re-render without correction matched the collected images pixel for pixel, so the loop
reproduces the collection. Typical error in px (bias), on the 10,772 patches valid in all three outputs:

| Wanted blur | Runs | No correction | Card-curve A | Scene-curve A |
| --- | --- | --- | --- | --- |
| 2–13 px | 21 | 1.24 (+1.24) | 0.79 (+0.58) | **0.69** (−0.13) |
| 13–30 px | 24 | 3.62 (+3.62) | 2.24 (+1.92) | **1.69** (+0.44) |
| 30–56 px | 23 | 10.90 (+10.90) | 7.39 (+6.02) | **3.75** (+0.50) |

![Validation loop](figures/phase3_val_loop.png)

**Figure 34.** Measured against wanted blur on the validation scenes, one dot per run and 4 px band of r\*.

The scene-curve A meets all three parts of its rule. At 30–56 px it removes about two thirds of the error left
without correction and half of what the card-curve A leaves, and its bias is close to zero in every band. What
remains differs from run to run: each run has its own offset, up to ±15%, and about a third of the rest is
shared by the patches of one object.

### 5.4 Correction A with tiles

**Anchors.** We asked for D = 12 everywhere on the brick card, the case where part of the image stays sharp, and
added a D = 0 window at the centre of each of the 9 tiles (Figure 35):

| | No windows | Windows of 16 px |
| --- | --- | --- |
| patches blurred | 89% | 100% |
| median blur | 15.1 px | 22.8 px |
| ratio to the curve (21.8 px) | 0.69 | 1.05 |

Without windows one tile stays at about 2 px. With nine windows of 16 px, which cover 0.15% of the image, the
whole card blurs evenly and within 5% of the curve. 16 px, the smallest size we tried, meets the size rule, so the
anchor A uses it.

![Anchor test](figures/phase3_anchor_test.png)

**Figure 35.** Top: D = 12 everywhere. Bottom: the same, with nine 16 px windows of D = 0 (red squares). Left: the
map. Middle: BokehNet. Right: measured blur per patch.

**The tile model.** The band curves of the tile-aware A were fitted on 3,022 tiled calibration readings: the 24
uncorrected closed-loop runs, the probe maps and the constant maps (Figure 36). Predicting each calibration scene
from the other three, the mean error is 4.48 px without correction, 3.35 px from D alone (the card-curve A) and
1.89 px with the tile model.

![Tile model](figures/phase3_tile_model.png)

**Figure 36.** The three band curves. Left: the tile holds something sharp. Right: nothing in it is sharp.

The "something sharp" band follows the data from D = 0 to 40. The "nothing sharp" band shows the dead zone below
D ≈ 12 and has no readings between D = 12 and 15 or between 22 and 30, where it interpolates. The middle band has
data only up to D ≈ 20 and is flat at 38 px above D = 25, so larger blurs in that band cannot be reached.

**Closed loop on the calibration scenes.** 4 scenes × 6 lens settings, tiled, one seed. Typical error in px (bias),
on the planes every method measured:

| Wanted blur | Planes | No correction | Card-curve A | Anchor A | Tile-aware A |
| --- | --- | --- | --- | --- | --- |
| 2–13 px | 41 | 2.56 (−2.58) | 2.54 (−2.05) | **1.58** (+1.49) | 2.45 (+1.77) |
| 13–30 px | 28 | 6.58 (−7.04) | 5.79 (−4.43) | 3.19 (+3.19) | **2.85** (+0.36) |
| 30–56 px | 12 | **4.33** (−2.60) | 6.10 (+3.91) | 10.27 (+8.74) | 5.50 (+5.31) |

![Tiled closed loop](figures/phase3_tiled_closed_loop.png)

**Figure 37.** Measured against wanted blur on the calibration scenes, tiled, one mark per plane and lens setting.

- **The stuck planes are gone with both new corrections.** Without correction, and with the card-curve A, many
  planes behind the focus that want 10–23 px come out at about 2 px, because nothing in their tiles is sharp. With
  anchors or with the tile model they follow the wanted blur (Figure 37).
- **At 13–30 px the tile-aware A is best,** 2.85 against 6.58 px, with a bias of +0.36 px. The anchor A comes second
  (3.19 px) but blurs too much by about 3 px: once its tiles hold something sharp, BokehNet gives more than the card
  curve, measured on tiles that were not always so, predicts.
- **At small blurs the anchor A is best** (1.58 against 2.56 px), again with a positive bias.
- **At 30–56 px every correction overshoots.** All 12 marks in this band are the plane nearest the camera, one per
  scene, under the three lens settings that blur it most. These planes already share their tiles with sharper
  planes, so BokehNet gave them almost the wanted blur without correction (bias −2.6 px). Every correction raised
  their D by about 15–20% and they overshot, most with anchors (+8.7 px).

**Verdict.** By the rule fixed before the loop, none of the three tiled corrections succeeds: each fails at 30–56
px, where the error grows and the bias moves away from zero. Each meets the other two parts of the rule.

**Cost of the anchors.** Around the windows, against Blender's render, PSNR is 27.80 dB with anchors and 27.97 dB
without, and SSIM 0.846 and 0.799, over 24 runs. The sharp spots cost 0.2 dB of PSNR. SSIM rises, probably
because the surroundings of each window, which the comparison includes, now blur more as they should.

### 5.5 Correction B without tiles

**Training.** A memorising test on 4 runs first failed: B's addition started small and noisy, and learned far
too slowly. With its last layer starting at zero, so that B starts equal to A, it memorised the runs: the error
of D fell from 1.93 (A) to 0.055, with 98.4% of the pixels within 0.5 (Figure 38).

![Overfit test passed](figures/phase4_overfit_passed.png)

**Figure 38.** The memorising test: error of D over the middle of the patches, against A.

On the full data, the validation error barely depended on the smoothness weight (0.728, 0.744 and 0.741 for
λ = 0, 0.01 and 0.1), so we used λ = 0. Training and validation error end equal (0.741 and 0.745) and stop
falling after epoch 60–80, so B does not overfit (Figure 39).

![Training curves](figures/phase4_train_curves.png)

**Figure 39.** Training and validation error of the first form of B, λ = 0.

**Offline, B beats A.** Given the measured blur of the validation runs, how close is the D each method names to
the D that was really asked for? Error of D in Genfocus units, 36 runs:

| | Scene-curve A | B | Change |
| --- | --- | --- | --- |
| weighted (the loss) | 0.855 | **0.728** | −15% |
| plain, D = 0–8 | 0.83 | **0.73** | −12% |
| plain, D = 8–33 | 2.12 | **1.69** | −20% |

Where A is far off for a whole run, B moves D the other way, so it seems to learn "this scene blurs too much"
from the image (Figure 40).

![Validation samples](figures/phase4_val_samples.png)

**Figure 40.** Four validation runs, evenly spaced in the list: image, A, B, the true D, and what B added.

**In the loop, B does not beat A.** We rendered the 36 validation runs again with B's map. Typical error in px:

| Wanted blur | No correction | Scene-curve A | B | Runs where B wins |
| --- | --- | --- | --- | --- |
| 2–13 px | 1.28 | **0.76** | 0.98 | 9 of 21 |
| 13–30 px | 3.62 | **1.69** | 1.97 | 7 of 24 |
| 30–56 px | 10.53 | **3.75** | 5.32 | 10 of 23 |

![B in the loop](figures/phase4_closed_loop.png)

**Figure 41.** Measured against wanted blur on the validation scenes, for A and B.

(The numbers differ slightly from Section 5.3 because the patches valid in all outputs change when B is one of
them.) B fails the rule at 13–30 px (error not smaller, bias worse by 1.35 px) and at 30–56 px. Its bias grows
more negative with the blur, −0.91 px at 13–30 px: given the clean wanted blur, it names 1.0 too little D at
D = 16–24 and 1.6 too little at 24–34, where A is within 0.1. Outside the valid patches it also moves the map by
more than 1 unit on 30% of the area, which the loop cannot judge.

**The forward model finds nothing beyond the curve.** A likely cause of the failure is the direction of the
regression: guessing D from a noisy r shrinks the answer towards the middle, while the loop needs the D that gives
a clean blur. The second form learns the forward direction instead. It memorised 4 runs to 0.1 px, but trained on
the full data it predicts the measured blur of the validation runs barely better than the curve alone:

| Error of the predicted blur | Forward model | Curve g alone |
| --- | --- | --- |
| weighted (the loss) | 1.63 | 1.68 |
| plain, all patches | 3.43 px | 3.44 px |
| 2–13 px | 0.98 px | 1.16 px |
| 13–30 px | 2.54 px | 2.56 px |
| 30–56 px | 4.99 px | 4.93 px |

Its best epoch was the 5th and its training error fell only from 1.56 to 1.52: it finds little to learn. It
explains about 3% of the residual r − g(D). Inverted on three validation runs it moved A's map by 0.04–0.12 units
of D, under 1%, so a closed loop would return A's result.

Without tiles, then, the image adds almost nothing to the blur once D is known. The run offsets of Section 5.3 are
real, but nothing in a 256 px view of the image predicts them; the seed is the likeliest source. The first form's
offline gain was most likely the shrinkage of a noisy regression, not knowledge of the image.

#### Correction B with tiles

We repeated the forward model for the tiled mode on 240 tiled runs (204 train, 36 validation). Its baseline is the tile
model of Section 5.4, fitted on the calibration scenes and not refitted; the network adds a smooth correction to it and takes the
tile's lowest D as an extra input. At use time the same inversion starts from the tile-aware A. A memorising test on 4 runs passed
after 3000 epochs (error of r 0.10, 0.03 and 0.39 px in the three bands). On the validation runs the network predicts the
measured blur 28% better than the tile model alone (weighted error 1.64 against 2.30), far more than without tiles. Most of this is
not the image: with the image blanked the network still reaches 1.73, and a plain ×1.09 rescaling of the tile model reaches 2.08.

In the closed loop, on the 36 validation runs and 10,657 patches valid for every method:

| Typical error (bias), px | none | tile-aware A | B |
| --- | --- | --- | --- |
| 2–13 px | 1.04 (0.00) | 2.97 (+2.97) | 1.27 (+1.06) |
| 13–30 px | 2.48 (−0.37) | 2.96 (+2.65) | **1.65** (+0.41) |
| 30–56 px | 2.80 (−0.92) | 9.45 (+9.43) | 4.95 (+4.38) |

B meets the rule we fixed beforehand against the tile-aware A (smaller error at 13–30 and 30–56 px, bias not worse), and has the
smaller typical error in 20 of 21, 22 of 24 and 20 of 23 runs per band. But the tile-aware A over-blurs on these varied scenes, so the bar
is low, and the plain map is better than B at 2–13 and 30–56 px; B wins only at 13–30 px. B also keeps a bias of +4.4 px at
30–56 px. In short, B repairs much of what the tile model gets wrong on new scenes, largely as a recalibration, and does not make the
tiled mode better than using the map as it is outside the middle band.

### 5.6 The final test on held-out scenes

*Draft written 23 December; numbers are final for both modes. The untiled results come first, the tiled ones after Figure 43.*

**Setup.** Eight realistic scenes that no step of the work had seen, each rendered in Blender with four lens
settings (focus 1.5 and 4 m, f/1.8 and f/2.8), and two BokehNet seeds each: 64 images per method, in each of the two
modes (with and without tiles; the two are never mixed). The protocol, the
metrics and the success rule were written and committed before the test scenes were opened. The primary number
is the median of |r − r\*| over the valid texture patches of an image, then the mean over seeds, lens settings
and scenes, with a 95% bootstrap interval over the eight scenes. Applied to Blender's own picture, the same ruler
reads 0.08 px, so the errors below are BokehNet's.

| | Blur error, px [95% interval] | Change against none | Bias, px | LPIPS (objects) |
| --- | --- | --- | --- | --- |
| No correction | 2.28 [1.95, 2.60] | – | +2.50 | 0.096 |
| Card-curve A | 1.61 [1.28, 1.92] | −30% [−39, −22] | +1.73 | 0.094 |
| **Scene-curve A** | **0.89 [0.70, 1.10]** | **−61% [−68, −54]** | +0.51 | 0.097 |
| B (first form) | 1.57 [1.09, 2.10] | −31% [−53, −7] | −1.04 | 0.132 |

The interval of the change is a bootstrap over scenes of the change of the means, the number the column prints.

**The curve fitted on varied scenes holds up.** It removes 61% of the error on scenes it never saw, in every one
of the eight scenes, and the interval excludes the 30% the proposal asked for. The card curve does about half as
well. The gain is larger for the hard settings (focus 1.5 m: 3.62 to 1.19 px) than for the easy ones (4 m: 0.95 to
0.60 px). Image quality does not move: LPIPS, SSIM and PSNR of the two A's equal those of no correction, within the
spread between images (Figure 42).

![Measured against wanted blur](figures/phase5_scatter.png)

**Figure 42.** Measured against wanted blur for the valid patches of all 64 images per method; top row without
tiles, bottom row with tiles. The dense column at about 26 px is the background photo, whose wanted blur is that of a
point at infinity. With tiles the same wanted blur is drawn anywhere between about 10 and 35 px, depending on what else
lies in the tile.

**B does not carry over.** The network that won offline and lost in the validation loop loses again: its error is
1.57 px against 0.89 px for the curve alone, it is worse than the curve in five of the eight scenes, it
under-blurs (bias −1.04 px), and its images are further from Blender's (LPIPS 0.132 against 0.096). What it learned
from the training scenes behaves like the shrinking of a noisy regression, not knowledge of the image.

**What the test covers.** Two limits belong next to these numbers. First, 63% of the valid patches are the
background photo, which has one wanted blur; on objects alone the result is the same (median error 2.29, 1.57, 1.04
and 1.62 px for the four rows, so −55% for the scene-curve A). Second, near surfaces tilt in depth, so few of
their patches pass the rule that wanted blur is nearly constant inside a patch: of about 370 valid patches per
image, 23 lie in front of the focus, and the 30–56 px band holds one patch per image on average, in 6 of 64
images. The test therefore speaks for wanted blur up to about 30 px, mostly behind the focus plane, and says nothing
about the largest blurs.

> **[OPTIONAL: a loose-rule version of the blur metric. Note to the authors, to go over when we read the paper; delete or
> keep after we decide.]**
> *What it would be.* A second reading of the same outputs, with the rule on which patches count relaxed: today the
> wanted blur may vary by at most 5% of its value inside a 64 px patch and by 10% over the area the blur reaches
> (Section 4.2); for example 20% and 25%. Tilted near surfaces such as a table or floor would then pass, and the
> front-of-focus and 30-56 px bands, nearly empty above, would have patches. For the tiled mode this is where the
> corrections were weakest (the near planes at 30-56 px).
> *What it would cost.* The ruler fits one disc per patch, so a patch whose blur changes across it is read less
> exactly. The control is Blender's own picture read with the same loose rule: if it stays under about 0.5 px, the
> version measures BokehNet and not the ruler; if not, we drop it. It would be a post hoc sensitivity analysis with one
> setting fixed beforehand, shown next to the primary result and never in its place. It needs no new renders, only about
> 2 hours of CPU on the cluster after the tiled runs, plus a short script.
> *To decide when we read:* do we want it; the one setting; the control threshold; which bands to report. The action
> items are in `reports/todo.md`, section 3b.

**Point lights.** Of the lights that the thin lens blurs to at least twice their sharp size, Blender's picture
shows 97% as blurred discs by our measure, and BokehNet's output 20% without correction, 18% and 17% with the two
curves, and 14% with B. About one light in five becomes a disc whatever the map says (Figure 43).

![One scene](figures/phase5_once_untiled.png)

**Figure 43.** One test scene, one lens setting: sharp input, Blender, and each method (top); the same image
cropped on a close-up (middle); wanted blur, and the error per valid patch (bottom). The small bright lights of
Blender's picture are gone in every output.

**With tiles.** The same eight scenes, lens settings and seeds, now in BokehNet's default tiled mode, with five rows: no
correction, the card-curve A, the anchor A, the tile-aware A (the A we chose for this mode), and the tiled B, the
forward model that sits on the tile model.

| | Blur error, px [95% interval] | Change against none | Bias, px | LPIPS (objects) |
| --- | --- | --- | --- | --- |
| No correction | 3.54 [2.54, 4.54] | – | −2.64 | 0.107 |
| Card-curve A | 2.87 [2.36, 3.33] | −19% [−35, +13] | −0.37 | 0.119 |
| Anchor A | 2.51 [1.86, 3.15] | −29% [−54, +12] | +2.65 | 0.119 |
| Tile-aware A | 3.19 [2.39, 3.99] | −10% [−39, +42] | +1.87 | 0.124 |
| **B (forward model)** | **2.25 [1.69, 2.89]** | **−36% [−52, −16]** | −0.14 | 0.109 |

**Tiles cost accuracy, and the tile corrections do not clearly pay it back.** With tiles the uncorrected model is
off by 3.54 px, against 2.28 px without, and it under-blurs (−2.64 px) where the untiled model over-blurs. The three
corrections that come from the tile analysis improve it by 10 to 29%, but their intervals include zero, and none
reaches the 30% the proposal asked for. Each helps in five or six of the eight scenes and hurts in two,
`desk_with_lamp` and `kitchen_counter`, where the plain model is already within 1.5 px; there the tile-aware A is
worse by 239% and 90%. All three overshoot (bias +1.9 to +2.7 px for the anchor and tile-aware A), they raise LPIPS on
objects (0.119 to 0.124 against 0.107), and at focus 4 m the tile-aware A is worse than doing nothing (2.28 against
1.67 px). The sharp anchors themselves are cheap: against the card curve they cost 0.01 dB of PSNR on the whole image
and 0.36 dB on objects.

**B is the only correction that beats doing nothing with an interval clear of zero.** It removes 36% of the error
(−52 to −16%), it has almost no bias (−0.14 px), and its images are not further from Blender's (LPIPS 0.109 on
objects, 0.100 on the whole image against 0.112). It beats the tile-aware A it was built on, in all eight scenes
(−29%, interval −42 to −15%); against the anchor A it cannot be told apart (−10%, interval −34 to +30%). By band of
wanted blur it wins only at 13–30 px (2.83 against 4.21 px for no correction); at 2–13 px the plain map is best (1.72
against 2.03 px), as the validation loop had shown.

**Where the gain comes from.** Split by what the patch lies on, the result changes. On object patches no tiled
correction clearly helps: no correction 2.20 px, B 2.08 px (−6%, interval −48 to +57%), and the three A's are worse
(+39% to +53%). On the background photo, which holds 63% of the patches, no correction is at 3.59 px and B at 2.44 px
(−32%, interval −45 to −12%; the anchor A is at 2.68 px). So the 36% is mostly a gain on the background photo, one
wanted blur far behind the focus; whether it carries to objects, or comes from what B was trained on (Section 7), the
test cannot say.

![One scene, tiled](figures/phase5_once_tiled.png)

**Figure 44.** One test scene, one lens setting, with tiles (B is not drawn in this figure). The plain model is off by
10.8 px over the whole wall (the error map is saturated); the three A's bring it down to 4.4–6.8 px, at the price of
a higher LPIPS (0.141 to 0.208 against 0.120).

**Point lights, again.** Blender shows 97% of the lights as discs; with tiles the outputs show 18% (no correction),
21%, 16%, 20% and 19% (B). No map changes it.

**Against the success rule.** Without tiles, the scene-curve A passes the first two points (−61%, LPIPS unchanged)
and B fails the third. With tiles, no A passes the 30% point, the A's fail the LPIPS point on objects, and B passes
the LPIPS point and beats the tile-aware A.

## 6. Discussion

**Obedience is more than a gain error.** We hoped for a smooth curve that only needed inverting. We found one, but
several effects do not fit it:

| Problem | Can a curve (A) fix it? | Did seeing the image (B) help? |
| --- | --- | --- |
| Wrong size, same for all content | yes | – |
| Too much blur on varied scenes (untiled) | mostly, if the curve is fitted on varied scenes | no: both forms of B found nothing beyond the curve |
| Offsets between textures and runs | no | no: not predictable from the image |
| Dead zone (mostly gone without tiles) | no | not tested |
| Tiling | not alone; anchors or a model of the tiles fix the stuck planes, but overshoot at large blur | partly: B halves the tile model's error on new scenes, mostly by recalibrating it, and stays behind the plain map at 2–13 and 30–56 px |
| Point lights | no | no map we tried makes a disc |

**A controlled test can miss how a model behaves in use.** Our tiled curve looked reliable on probe maps and
failed on the first realistic scene, because probe maps always contain something sharp in every tile. Running one
realistic example before a large batch exposed the tile rule.

**An offline win is not a win in use.** The first form of B named the requested D 18% better than A on held-out
scenes and still lost in the loop. Offline it reads a noisy measured blur on a grid of patches; in use it gets the
clean wanted blur everywhere. Only the closed loop measures what a user gets, and a model of the forward direction
told us more about what can be learned than the inverse model's score did.

**Where the data came from mattered more than the model.** The same kind of curve, fitted on varied scenes instead
of flat cards, halved the error at large blurs. Much of what we first took for content-dependent error was a
different average behaviour on realistic scenes.

**The tiled mode.** Both corrections built on the tile rule do what the rule predicts: they remove the planes left
sharp, which was the largest tiled failure. The tile model does so without touching the image and with almost no
bias in the middle band; anchors do so at a small image cost, but make BokehNet blur more than the curve they
invert. Neither handles regions that BokehNet already blurs correctly, as the near planes at large blur show: a
tiled correction should change the map only where the tile rule says BokehNet will fail. The tile model was
meant to do this, but its middle band has no data above D ≈ 20, exactly where these planes lie.

## 7. Limitations

- **All data is synthetic.** BokehNet may behave differently on real photos.
- **One seed per closed-loop run.** The run-to-run offsets may partly be seed effects, which we did not separate.
- **The tiled corrections were developed and tested on the same 4 calibration scenes** of flat, textured planes.
  The untiled scene-curve A was checked on separate validation scenes, and then on the eight held-out test scenes
  (Section 5.6). The tiled corrections were evaluated there too, and did not carry over as the calibration suggested:
  the tile rule's corrections improve the plain model by 10 to 29% with intervals across zero.
- **Eight test scenes, a background that is 63% of the patches.** The intervals are over eight scenes. The background
  photo has one wanted blur, so a correction that learns it looks good in the average: tiled B improves the background
  by 32% and the objects by 6%. Object-only results are reported in Section 5.6, but each rests on the same eight scenes.
- **The tiled B was not compared with a refitted tile model.** Most of its offline gain comes from D and the tile, not the image, so how much of it a plain refit of the tile model on varied scenes would give is unknown.
- **Blur up to 56 px only.** All corrections are built and judged for D ≤ 33. On the test scenes only blur up to about 30 px, mostly behind
  the focus plane, has enough valid patches (Section 5.6; a loose-rule check is proposed there).
- **The anchor size was chosen on one flat card at one D**, and windows smaller than 16 px were not tried.
- **The ruler finds the best-fitting uniform disc.** If BokehNet's blur has another shape, r is an effective size.
- **Training patches at large D come mostly from walls and big surfaces**, so a learned correction sees little of
  small objects there.

## 8. Conclusion and future work

BokehNet does not draw the blur its map asks for. Without tiles the error is mostly a scene-level gain, and an
inverse curve fitted on varied scenes removes most of it; networks that see the image add nothing measurable.
With tiles, the blur of a region depends on whether its tile holds something sharp, a property of the
implementation rather than of the learned model, and a correction must either add sharp anchors or model the
tiles. Both remove the planes left sharp and the tile model nearly halves the error at 13–30 px, but neither
yet avoids overshooting regions that BokehNet already blurs correctly. Point lights remain out of reach of any correction that only
changes the map.

On eight held-out realistic scenes, the untiled scene-curve A removes 61% of the blur error and nothing we tried
adds to it. With tiles the plain model is 55% worse than without (3.54 against 2.28 px) and no correction recovers
that: the best, the forward model B, reaches 2.25 px, the level of the untiled model with no correction, and does so
mostly on the background. For a user, the advice is to run the model without tiles when memory allows and apply the
scene-curve A; with tiles, use B and expect the gain on large surfaces, not on objects.

**Future work.** Refit the tile model on varied scenes, which would show how much of the tiled B's gain is
recalibration, and why it helps the background more than objects. Read the test with a looser rule on which patches
count, so that tilted near surfaces are included (Section 5.6). Extend the corrections to stronger lenses and blurs
above 56 px.

## References

1. Tuan Mu, C.-W., Huang, J.-B., Liu, Y.-L. *Generative Refocusing: Flexible Defocus Control from a Single Image.* ICLR 2027, arXiv:2512.16923.
2. *AnyBokeh: Physics-Guided Any-to-Any Bokeh Editing with Optical Fingerprint Transfer.* arXiv:2606.31959, 2026.
3. Potmesil, M., Chakravarty, I. *A Lens and Aperture Camera Model for Synthetic Image Generation.* SIGGRAPH 1981.
4. Peng, J. et al. *BokehMe: When Neural Rendering Meets Classical Rendering.* CVPR 2022.
5. Black Forest Labs. *FLUX.1-dev.* 2024.
6. Lipman, Y. et al. *Flow Matching for Generative Modeling.* ICLR 2023.
7. Hu, E. et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
8. Tan, Z. et al. *OminiControl: Minimal and Universal Control for Diffusion Transformer.* ICCV 2025.
