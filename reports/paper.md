# Does the Model Draw the Blur We Ask For?

**Measuring and correcting the defocus response of a diffusion-based refocusing model**

*Authors: [names]*

> [!TIP]
> **How to read this version.** It is written for the two of us, to go over the whole project again. Boxes titled
> **Didn't win** mark every idea that lost or was not used, with a recommendation to keep it in the final paper or remove it. Method names are
> listed in Appendix B, and the source file of every table in Appendix A.

## Abstract

Genfocus adds lens blur to a sharp photo with BokehNet, a 12-billion-parameter diffusion model steered by a *defocus map*: one number
per pixel that says how much blur to draw. The original work does not test whether the model draws the amount it is asked for. We measure
it against exact ground truth from Blender, and correct it without retraining, by changing the map before it enters the model.

**Without tiles**, BokehNet draws too much blur. Inverting a response curve fitted on varied scenes removes 61% of the blur error on eight
held-out scenes (2.28 to 0.89 px, 95% interval of the change −68 to −54%). A network that also sees the image does not beat the curve.

**With tiles**, the default mode, the blur of a region depends on what else lies in its 512 px tile: it comes out right next to something
sharp, and too weak otherwise. The error is larger (3.54 px). Two corrections built on this rule help on simple scenes, but not
reliably on held-out ones. A learned forward model is the only correction clearly better than none (2.25 px, −36%, interval −52 to −16%),
and its gain is mostly on the background, not on objects.

**In both modes**, only about one point light in five becomes a disc, against 97% in Blender's picture, and no map we tried changes that.

## 1. Introduction

Ask BokehNet for a blur disc 23 px wide, and you may get 3 px (Figure 1).

![The question in one picture](figures/paper/question.png)

**Figure 1.** One textured plane, 11.8 m away, with the lens focused at 1.5 m. Left: the sharp input. Middle: Blender's lens.
Right: BokehNet with tiles, uncorrected, asked for the same blur.

This matters beyond photography. Generative models are steered by *conditions*: a text prompt, a depth map, a mask. How well the output
obeys the condition is hard to measure for text. A defocus map holds one number per pixel, so obedience can be measured in pixels.

**Our approach is predistortion.** Imagine a printer that prints every page 10% too small. You can repair the printer, or you can send
it an enlarged file. We do the second: BokehNet stays frozen, and we change the map before it enters (Figure 2).

![The system](figures/paper/system.png)

**Figure 2.** The system. The scene's depth and a chosen lens give the blur we want, r\*. A correction turns r\* into the map D to
ask for. BokehNet draws, and the ruler measures the result, r.

We study two kinds of correction. **Correction A** inverts a measured response curve and involves no learning. **Correction B** is a small
network that starts from A and also looks at the image. BokehNet can run in two modes, *tiled* (its default at our image size) and
*untiled*. They fail in different ways, so each mode has its own curve, A and B.

**The answer in one table.** Median blur error on eight held-out scenes:

| | No correction | Best correction | Change [95% interval] |
| --- | --- | --- | --- |
| Without tiles | 2.28 px, too much blur | **0.89 px**, scene-curve A | −61% [−68, −54] |
| With tiles | 3.54 px, mostly too little blur | 2.25 px, B (forward model) | −36% [−52, −16] |

**Contributions.**

1. A ruler for blur size on texture and on point lights, validated on renders with a known answer.
2. Response curves of BokehNet in both modes, and four ways in which it departs from a lens: a gain error, a dead zone for small
   blurs, point lights that never become discs, and the dependence on tile content.
3. A tile rule that explains the tiled failures. It was found on simple scenes and holds on the held-out ones.
4. An inverse curve for the untiled mode that removes most of the blur error on scenes it never saw.
5. An honest comparison with learned corrections, including one that wins offline and loses in use, and why.

**Three symbols are used throughout:**

| Symbol | Meaning | Unit |
| --- | --- | --- |
| r\* | the blur we want: the diameter of the blur disc | px, in a 1024 × 1024 image |
| D | the value we put in the defocus map | Genfocus units, 0 to 100 |
| r | the blur we measure in the output: also a diameter | px |

## 2. Related work

**Generative refocusing.** Genfocus [1] first restores a sharp image, then draws new blur with BokehNet. Its evaluation covers how
realistic the result looks, and whether asking for more blur gives more blur. It does not check the amount. AnyBokeh [2] is concurrent
work on physics-guided blur editing.

**Classical blur rendering.** The thin-lens blur model goes back to Potmesil and Chakravarty [3]. BokehMe [4] combines a classical
renderer with a neural one. It is the simulator behind Genfocus's training data, so its definition of the blur value suggests what the
units of D should mean.

**The generator and its control.** BokehNet builds on FLUX.1-dev [5], a model trained with flow matching [6]. It is specialised with
LoRA [7] and receives its conditions as in OminiControl [8].

**What is different here.** As far as we know, nobody has measured the blur size such a model draws against the size it was asked for. We
also correct the model through its condition. Retraining is not an option, because the Genfocus training code is not released.

## 3. Background

### 3.1 Thin lens: how much blur is correct?

A lens collects a cone of light from each point and bends it back together. If the point lies on the focus plane, the cone closes exactly
on the sensor. Otherwise the sensor cuts the cone where it is still open, and the point becomes a disc (Figure 3), the *circle of
confusion*. Its diameter is our measure of blur.

![Light cones](figures/paper/lens.png)

**Figure 3.** Why out-of-focus points become discs (not to scale).

For focal length f, f-number N, focus distance S₁ and object distance S₂, the diameter is

$$
r^* = K \cdot \left| \frac{1}{S_1} - \frac{1}{S_2} \right|, \qquad K = \frac{f^2}{N \cdot \text{pixel size}}
$$

**Blur is linear in 1/distance, not in distance.** Objects close to the camera blur quickly, while far objects level off
(Figure 4). With f = 50 mm, f/1.8 and a 36 mm sensor, K is 39.5 px·m. Focused at 1.5 m, an object at infinity gets 26.3 px, and an
object at 0.5 m gets 52.7 px.

![Blur against distance](figures/paper/blur_vs_depth.png)

**Figure 4.** Wanted blur for a lens focused at 1.5 m. The same curves become straight lines when drawn against 1/distance.

The textbook formula has an extra factor S₁/(S₁ − f), because a real camera moves its sensor to focus. Blender does not. At 1.5 m the
difference is 3.4%. Blender is our ground truth, so we follow Blender.

### 3.2 BokehNet: how the map enters the model

**Generation.** A flow-matching model learns a direction of travel: at every point between pure noise and a real image, which way leads to
the image. Generation starts from random noise and follows these directions in small steps, 28 in our case. The random *seed* fixes the
starting noise. The same seed and inputs give the same image, and other seeds show how much the output varies.

**Conditioning.** FLUX.1-dev is a general text-to-image model. BokehNet is a LoRA on top of it: the original weights stay as they are, and
a small low-rank addition to them is trained for the new task. The sharp image and the defocus map are both encoded into *tokens*, each
covering 16 × 16 px (Figure 5), and the transformer reads them next to the tokens of the image it is generating. So the map is
treated like a picture. Nothing in this design guarantees that a value of 20 gives a blur of a fixed size.

![How BokehNet works](figures/paper/bokehnet.png)

**Figure 5.** BokehNet's inputs and output. In the map, brighter means more blur.

**From depth to map.** Genfocus computes

$$
D = \left| k \cdot \left( \frac{1}{\text{depth}} - \frac{1}{\text{focus depth}} \right) \right|
$$

where k sets the blur strength, then divides D by 100 and clips it to 0–1. A request above 100 is silently cut, and the absolute value
removes the sign, so the map cannot say whether a pixel lies in front of the focus plane or behind it.

**Units.** The Genfocus code does not say whether D is a radius or a diameter. In BokehMe it is a disc *radius*, and our measurements
agree (Section 5.1). So to get a diameter r\*, a user should ask for **D = r\*/2**. We call this "no correction". A perfectly obedient
model would give r = 2D.

### 3.3 Tiles

At 1024 px, Genfocus by default cuts the image into 9 overlapping tiles of 512 px, which start at 0, 448 and 512 px along each axis. At
every step it denoises each tile separately and blends the results with Gaussian weights. A tile sees only its own piece of the map
(Figure 6). We call this the *tiled* mode, and denoising the whole image at once the *untiled* mode.

![The nine tiles](figures/paper/tiles.png)

**Figure 6.** A map of five planes, and what each tile sees of it. Only the left tiles of the two lower rows contain plane 1, which is
almost in focus. The top-left tile holds only plane 4 and background.

## 4. Method

### 4.1 Data

All scenes are made in Blender from free CC0 assets, so depth and correct blur are known exactly. Three groups never mix (Figure 7):

| Group | Content | Used for |
| --- | --- | --- |
| Calibration | 3 point-light boards, 4 scenes of textured planes, 4 full-frame texture cards | the ruler, the response curves, the tile model |
| Training | 120 random scenes: 102 train, 18 validation | the scene-curve A, Correction B, comparing corrections |
| Test | 8 realistic scenes | locked until the end, used once (Section 6) |

![Example scenes](figures/paper/data.png)

**Figure 7.** Calibration and training scenes. The dots of the point boards are enlarged here, to stay visible.

**Training scenes** have 5 to 10 objects, up to about 15 m away: about half detailed models and half simple textured shapes, with varied
walls, floors and light. They are collages rather than rooms, because what matters is variety in texture and depth. Validation scenes use
their own textures, models and lighting. Each scene is seen by two random cameras focused on a visible surface, giving 240 BokehNet runs
per mode.

**Range.** Our lenses produce at most 56 px of blur, which needs D ≤ 25 untiled and D ≤ 33 tiled. All corrections are fitted and judged in
this range.

### 4.2 The ruler: reading a blur size off an image

BokehNet returns an image, not a number. On texture there is no disc to measure, so we ask an indirect question: *which disc blur turns
the sharp input into this output?*

1. Blur the sharp image with discs of many diameters.
2. Compare each result with BokehNet's output inside a small box, after fitting a brightness gain and offset per colour channel, so that a
   small colour shift does not count as blur.
3. The diameter with the smallest error is r (Figure 8).

![The ruler at work](figures/paper/ruler.png)

**Figure 8.** A real reading (bark, D = 8, tiled). The trial of 16.4 px looks like BokehNet's output, and the error curve has its
minimum there.

**Confidence** tells us whether to trust a reading:

$$
\text{confidence} = 1 - \frac{\text{smallest error}}{\text{median error over all trials}}
$$

A deep, clear dip gives a value near 1; a box without texture gives a value near 0. We keep readings with a confidence of at least 0.7. If
the best trial is the largest one, the box has been blurred flat and the reading is recorded as unmeasurable. All comparisons are made in
*linear light*, because blur averages light, while PNG files store brightness on a curve made for human vision. For point lights the ruler
counts the pixels brighter than half the disc's level, and converts that area into a diameter.

**Validation.** On Blender's own lens renders, where the formula gives the answer, the median error for blurs of 4 px and more is **0.1% on
texture** and **2.9% on points** (Figure 9). Below about 1.4 px the ruler cannot tell blur from sharpness.

![Ruler validation](figures/phase1_ruler.png)

**Figure 9.** 3,768 measurements on Blender renders. Left: measured against expected. Right: relative error. The points at −50%
are blurs of about 1.4 px or less, which read as zero.

### 4.3 Probing the response

To measure how the model responds, we ignore depth and design the maps ourselves, so that one image tests several values of D
(Figure 10).

![A probe run](figures/phase2_probe_round1/card_sheet.png)

**Figure 10.** One probe run on bark (tiled). Each cell of the map asks for its own D. Labels: "requested D / measured r".

**Grid maps** have 3 × 3 cells with D between 0 and 40. We measure only the central 101 px of each cell, because a strong neighbour's blur
can spill up to about 100 px across the border. **Constant maps** ask for one D everywhere, between 50 and 100, and allow boxes of 261 px,
which large blurs need (Figure 11).

![Grid and constant maps](figures/phase2_sweep/map_types.png)

**Figure 11.** The two map types. The ruler measures inside the yellow boxes.

The tiled sweep has 50 runs on 4 textures (bark, brick, cobblestone, denim). The untiled sweep repeats its 40 main runs without tiles. The
layout decides which cell gets which D, and the seed decides only BokehNet's noise, so we average the 3 seeds of one layout first. In the
tiled sweep, 287 of 349 readings pass the confidence rule and give 160 averaged cells.

### 4.4 Correction A: invert the response curve

The *response curve* g answers "if I ask for D, how much blur do I get?": r = g(D).

**Fitting.** We use **isotonic regression**, which assumes only that more D never gives less blur. Wherever neighbouring averages go down, it
replaces them with their shared mean: the readings 3, 5, 4, 8 become 3, 4.5, 4.5, 8. No shape has to be chosen in advance.

**Inverting.** To get r\*, find r\* on the vertical axis and read off the D that produces it: D = g⁻¹(r\*). In Figure 12 we want
20 px. Without correction we ask for D = 10 and get about 17.5 px. The curve says that D = 11.2 gives 20 px, so we ask for 11.2.

![Predistortion](figures/paper/predistortion.png)

**Figure 12.** Correction A on the measured tiled curve.

Three details complete it. Where several D give the same r, we take the middle D. Above the top of the curve we ask for D = 100, and below
the blur that BokehNet leaves even at D = 0 (2.2 px tiled), we ask for 0. Small requests sometimes leave a region sharp (Section 5.1), and
we fit the curve only on the regions that did blur. The correction then gives the right size whenever BokehNet blurs at all.

> [!NOTE]
> **Didn't win: other ways to build the curve.** Two other treatments of small D were compared on held-out textures, before any corrected image
> was seen. Using only D ≥ 8 gave an expected error of 6.90 px, and averaging blurred and sharp regions 3.39 px, against 3.28 px for the
> chosen curve and 3.68 px without correction. A straight line instead of the isotonic curve tied (3.30 px).
> **Recommendation: remove.** The sentence above says what we use, and the choice hardly affects the results.

**Two sources of data.** The **card-curve A** inverts the curve measured on the texture cards. Both modes have one. The **scene-curve A** exists
only without tiles. It is the same kind of curve, fitted on the valid patches of the 102 train scenes, because the untiled mode blurs varied
scenes more than flat cards (Section 5.3). Every patch counts equally, and each 1-unit bin of D is reduced to its median before the fit
(Figure 13).

![The scene curve](figures/phase3_refit_curve.png)

**Figure 13.** The untiled curve fitted on the training scenes, against the card curve. The corrections use only D ≤ 33.

> [!NOTE]
> **Didn't win: counting every run equally.** Runs with few patches in a bin are mostly small objects and edges, where readings run high.
> In a 5-fold cross-validation on the train scenes this weighting gave 2.27 px at 2–13 px, against 1.22 px for equal patches.
> **Recommendation: remove.** It is a fitting detail.

### 4.5 Correction A with tiles

The tile rule (Section 5.2) says that a region blurs correctly only if its tile also holds something nearly sharp. We built two corrections on
it.

**Anchor A gives every tile something sharp.** It starts from the tiled card-curve A. In each of the 9 tiles it then sets a 16 px square to
D = 0, placed where the wanted blur in that tile is lowest, so that a sharp spot is least wrong there.

**Tile-aware A models the rule instead**, and leaves no marks in the image. For each pixel, let

$$
q = \frac{\text{lowest } D \text{ in its tiles}}{\text{its own } D}
$$

A small q means that the tile holds something much sharper, and q near 1 means that nothing is sharper. "Lowest" is the 2nd percentile of D
in a tile, and overlapping tiles are blended with BokehNet's own weights. The **tile model** is three response curves, one for each band of
q (below 0.3, 0.3–0.7 and 0.7–1.1), mixed linearly in between. It is fitted on 3,022 tiled calibration readings.

Inverting it is a loop, because changing D also changes the lowest D of the tile. We hold each tile's lowest D fixed, solve for every
pixel's D, update the tiles, and repeat until no pixel moves by more than 0.05.

### 4.6 Correction B: a network that sees the image

**Why a network?** A gives the same answer for every image. If BokehNet's error depends on texture or surroundings, only a module that sees
them can fix it. We cannot train through BokehNet, because it is too large and the ruler is not differentiable. Instead we collect pairs of
"asked for D, got r" on the training scenes: 204 train and 36 validation runs per mode (untiled: 76,163 and 10,867 valid patches). BokehNet
is not needed during training.

**First form: learn the inverse** (untiled). Given the measured r and the image, guess the D that caused it. In use, the network gets the
wanted blur instead (Figure 14). It predicts only a change to A, which is called a *residual* design:

$$
\hat{D} = g^{-1}(r) + \text{U-Net}(r, \text{image})
$$

![Learning the inverse](figures/paper/learn_inverse.png)

**Figure 14.** Collecting data, training and using the first form of Correction B.

A **U-Net** first shrinks the image step by step, to see large areas, then enlarges it again. Skip connections carry the fine detail
across (Figure 15). Ours has about 1.9M parameters and works at 256 × 256. Its last layer starts at zero, so before training B equals A.
The loss is the error of D̂ over the middle of every valid patch:

$$
L = \text{mean}\left( |\hat{D} - D| \cdot \frac{8}{\max(D, 8)} \right)
$$

Up to D = 8 every unit of error costs the same. Above it, being 10% off costs the same at every D.

![The network](figures/paper/unet.png)

**Figure 15.** The first form of Correction B: a U-Net whose output is added to Correction A.

**Second form: learn the forward direction** (both modes). This network learns what BokehNet does: the blur it draws for a given map and
image (Figure 16),

$$
\hat{r} = \text{baseline}(D) + \text{U-Net}(D, \text{image})
$$

The baseline is the curve g without tiles and the tile model with tiles. In the tiled mode the network also gets the lowest D of the tiles
as an input. The loss is |r̂ − r| · 16 / max(r, 16).

In use we search for the map whose predicted blur is the wanted one. We start from A's map, predict its blur, and move D by half of
(missing blur ÷ slope of the baseline). This is a damped Newton step, and it is repeated until nothing moves. The change is smooth and at most
25% of A's D (or 1 unit), so depth edges stay sharp, and an untrained network gives exactly A.

![The forward model](figures/paper/forward_model.png)

**Figure 16.** The second form of Correction B: a model of BokehNet, inverted when it is used.

**Why the direction matters.** Suppose a reading of 24 px comes from a true blur of 20 px with an error upwards, or from 28 px with an error
downwards. A network that must guess D from the noisy reading learns to answer with something typical of all these cases, so its answers
shrink towards the middle of the data. In use the wanted blur has no noise, but the network still holds back. In the forward direction
the noise is in the target, where averaging over many patches removes it.

> [!NOTE]
> **Didn't win: a smoothness term in B's loss.** Penalising rough maps made no difference. The weighted validation error was 0.728 without the
> term, and 0.744 and 0.741 with weights of 0.01 and 0.1. We trained without it. **Recommendation: remove.**

> [!NOTE]
> **Didn't win: memorising tests as a result.** Before training, each network had to memorise 4 runs, a standard check that the
> code and loss work. All final versions passed (first form: error of D from 1.93 to 0.055). **Recommendation: remove.** They say nothing about BokehNet.

### 4.7 Evaluation: the closed loop

We use BokehNet like a camera: compute r\* from depth and a lens, build the map with a correction, run BokehNet, and measure r
(Figure 2). Only this loop measures what a user gets.

**Valid patches.** We measure r in 64 px patches on a 31 × 31 grid. A patch counts if three things hold:

- its confidence is at least 0.7, and its best trial is not at the end of the range;
- D varies inside it by at most 5% of its mean (or 0.25 units);
- D is also almost constant around it, as far as its own blur reaches (within 10%, or 1 unit). Near a depth edge a wide blur mixes two
  depths, and no single disc fits.

**Scores.** The error of one run is the median |r − r\*| over its patches. The *typical error* in the loops is the median over runs. The
*bias* is the signed mean of r − r\*: positive means too much blur. We report three bands of wanted blur: 2–13, 13–30 and 30–56 px. Only
patches valid for every method are compared.

**Rules fixed before results.** Before each loop we wrote down what counts as success: a smaller typical error at 13–30 and 30–56 px than
the reference, a bias there that is not worse, and at most 0.3 px lost at 2–13 px. The final test has its own rule (Section 6).

## 5. Experiments

### 5.1 The response curve

#### With tiles: about 15% too little blur

**BokehNet follows its map on texture, but draws less than it was asked for** (Figures 17 and 18).

![The response curve](figures/phase2_response.png)

**Figure 17.** Top: measured blur against requested D, tiled. The dotted line is perfect obedience. We use fit c; a and b are the
alternatives of Section 4.4. Middle: the share of regions that blurred. Bottom: the spread over 3 seeds.

- **D is a radius.** From D = 8 up, the measured r is much closer to 2D than to D.
- **The gain is too low.** A fitted line gives r = 1.70·D + 0.3 (R² = 0.975), so the model draws about 85% of the requested blur. There is no
  ceiling up to D = 100.
- **The error is systematic.** The median spread between seeds is 0.63 px, while the shortfall is 5 px at D = 20 and 14 px at D = 40.
- **Texture matters a little.** At D = 50 and above, the four textures differ by 12–26 px, with no fixed order between them.

![One texture as D grows](figures/paper/texture_strip.png)

**Figure 18.** The centre of the bark card under constant maps (tiled, seed 0). At D = 10, a request for 20 px, the bark stays almost
sharp. At D = 100 it is too flat to measure.

**The dead zone: small requests are all or nothing.** Below D = 8 the readings do not scatter around a curve. They form two groups: regions
blurred to roughly 2D, and regions left sharp at about 2 px (Figure 19). The same patch of bark asking for D = 4 is blurred to 7.3 px in
one map and left sharp in another, where only the other eight cells differ (Figure 20). A logistic fit gives a 50% chance of
blurring at D ≈ 4.3 and 95% at D ≈ 9.6.

![Low D readings](figures/phase2_sweep/low_D_cells.png)

**Figure 19.** Each dot is one cell, with its spread over 3 seeds. The short bars show that the split is not random noise.

![Same cell, two maps](figures/phase2_sweep/low_D_context.png)

**Figure 20.** The top-left cell asks for D = 4 in both images. Labels: "requested D / measured r".

#### Without tiles: about 8 to 16% too much blur

Without tiles, the error changes sign: from D = 8 to 30 the model draws 8–16% too much blur on the cards. The dead zone almost disappears
(50% of regions blur at D ≈ 1.2, against 4.3 with tiles). Above D = 50 the curve is a rough guide, and it ends at D = 80, because no reading
at D = 100 passed the confidence rule (Figure 21).

![The untiled curve](figures/phase3_untiled_curve.png)

**Figure 21.** The untiled response curve against the tiled one. Right: the range our lenses need.

| D | 2 | 4 | 8 | 12 | 20 | 30 | 40 | 50 | 65 | 80 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tiled, r (px) | 4.5 | 7.2 | 13.2 | 21.8 | 34.7 | 51.7 | 65.8 | 92.7 | 111.8 | 129.8 |
| untiled, r (px) | 4.9 | 9.1 | 18.6 | 25.8 | 43.1 | 68.2 | 80.0 | 133.9 | 167.4 | 209.2 |
| tiled, r / 2D | 1.12 | 0.90 | 0.82 | 0.91 | 0.87 | 0.86 | 0.82 | 0.93 | 0.86 | 0.81 |
| untiled, r / 2D | 1.21 | 1.14 | 1.16 | 1.08 | 1.08 | 1.14 | 1.00 | 1.34 | 1.29 | 1.31 |

Both curves use only regions that blurred. The jump between D = 40 and 50 comes mostly from the change from grid to constant maps, outside
the range our lenses need.

#### Point lights are sharp or erased, never a disc

On lights of 2.5, 8 and 16 px, on black and on dark grey, BokehNet never drew the disc a lens would make (Figures 22 and
23). Survivors grew by at most 8 px, where a lens would add 46 px. On black, the 2.5 and 8 px lights all disappear from D = 6 up. With
D = 8 everywhere, 29 of 38 small lights pass through at 2.3 px, where a lens would give about 16 px.

![Growth and survival of lights](figures/phase2_probe_round2/points_growth_survival.png)

**Figure 22.** Left: how much the surviving lights grew, against what a lens would do. Right: how many lights were still there.

![Close-ups of lights](figures/phase2_probe_round2/board_16px_black_regions.png)

**Figure 23.** Lights of 16 px on black, sorted by D. In windows marked "failed" the light is gone, and only amplified background
remains.

Bright highlights are what makes bokeh recognisable, and no map we tried produces them. This is a limit of any correction that only changes
the map, so the corrections below are built on texture only.

### 5.2 The tile rule

**With tiles, a region gets the right blur only if its tile also holds something nearly sharp.** We ran the 4 calibration scenes of textured
planes under 6 lens settings each. Blender's render matched r\* with a median error of 0.02 px, so any gap is BokehNet's
(Figure 24):

- if the tile also holds something nearly in focus, a plane gets **105%** of the wanted blur;
- in between, 75%;
- if nothing in the tile is sharp, **22%**.

BokehNet seems to take the lowest D *in each tile* as "in focus". The probe maps show the same pattern. Planes behind the focus, which more
often sit in tiles of pure background, suffer most: for wanted blurs of 13–30 px they are 11.6 px short on average, against 3.6 px for
planes in front.

![Blur by tile content](figures/tiled_rule.png)

**Figure 24.** Left: tiled blur, by what else is in the tile. Right: the error that would remain at best. One curve lowers the mean
error from 4.5 to 3.4 px. A model that also knows the lowest D of the tile reaches 2.1 px.

**The same request without tiles is the direct test.** In one calibration scene, a plane 11.8 m away wants 23.0 px. It gets 2.9 px
with tiles and 21.3 px without. A second plane crosses two tiles: with tiles its left, middle and right parts get 13.4, 11.7 and 10.8 px,
and without tiles 16.9, 16.6 and 16.7 px. A flat card shows it too (Figure 25).

![D = 10 everywhere](figures/phase2_sweep/const10_tiling.png)

**Figure 25.** Brick with D = 10 everywhere. Left: tiled, almost unchanged. Right: untiled, evenly blurred.

**When nothing is sharp anywhere,** tiled blur starts late (Figure 26). From D = 15 up the model gives 80–95% of the perfect blur. At D = 12
the same request leaves some parts sharp (2–3 px) and blurs others (15–18 px) in one image. So blurs below about 20 px cannot be
requested reliably in a tile with nothing sharp, and 20 of the 25 such planes in our calibration scenes want less than that.

![Tiled constant maps](figures/tiled_gap.png)

**Figure 26.** One D everywhere, tiled. Each dot is one region.

### 5.3 Correction A without tiles

**A curve fitted on varied scenes removes about two thirds of the error at large blurs on unseen scenes.**

**On the calibration scenes there is little to fix.** Untiled BokehNet without correction has a mean error of 1.49 px (bias +0.73), against
4.48 px tiled. The card-curve A lowers it to 1.22 px (bias −0.16), mostly at large blurs (Figure 27).

![Calibration closed loop](figures/phase3_closed_loop.png)

**Figure 27.** Wanted against measured blur on the calibration scenes, one mark per plane and lens setting. "Correction A" is the
untiled card-curve A.

**Varied scenes blur more than flat cards.** On the 240 uncorrected runs of the training scenes, untiled BokehNet drew 17–27% more blur
than wanted, well above the card curve (Figure 28). In simulations with known blur the ruler was off by only about 1 px on such patches,
so the excess is BokehNet's.

| Wanted blur | r / r\*, calibration scenes | r / r\*, training scenes | Typical error, training scenes |
| --- | --- | --- | --- |
| 2–13 px | 1.00 | 1.27 | 1.8 px |
| 13–30 px | 1.03 | 1.17 | 3.7 px |
| 30–56 px | 1.08 | 1.23 | 9.2 px |

![Untiled BokehNet on the training scenes](figures/untiled_training_scenes.png)

**Figure 28.** Untiled, no correction. Most training scenes lie above the dotted line and above the card curve.

**On the 18 validation scenes** (36 runs) the scene-curve A is best in every band, and its bias is close to zero. Typical error in px
(bias), on 10,772 patches valid in all three outputs (Figure 29):

| Wanted blur | Runs | No correction | Card-curve A | Scene-curve A |
| --- | --- | --- | --- | --- |
| 2–13 px | 21 | 1.24 (+1.24) | 0.79 (+0.58) | **0.69** (−0.13) |
| 13–30 px | 24 | 3.62 (+3.62) | 2.24 (+1.92) | **1.69** (+0.44) |
| 30–56 px | 23 | 10.90 (+10.90) | 7.39 (+6.02) | **3.75** (+0.50) |

![Validation loop](figures/phase3_val_loop.png)

**Figure 29.** Measured against wanted blur on the validation scenes, one dot per run and 4 px band of r\*.

What remains differs from run to run: each run has its own offset, up to ±15%, and about a third of the rest is shared by the patches of one
object. This is the error that a network looking at the image might remove (Section 5.5).

> [!NOTE]
> **Didn't win: card-curve A, untiled.** It helps everywhere, but leaves twice the scene curve's error at 30–56 px, and removes 30% of the
> error in the final test against 61%. **Recommendation: keep.** The two curves are the same method on different data, which shows
> that the data mattered more than the model.

### 5.4 Correction A with tiles

**Both tile corrections free the planes that were left sharp, but every correction overshoots at large blurs.**

**Anchors work on a flat card.** We asked for D = 12 everywhere on brick, the case where part of the image stays sharp. Nine 16 px windows of
D = 0, 0.15% of the image, are enough to blur the whole card evenly (Figure 30):

| | No windows | Windows of 16 px |
| --- | --- | --- |
| patches blurred | 89% | 100% |
| median blur | 15.1 px | 22.8 px |
| ratio to the curve (21.8 px) | 0.69 | 1.05 |

![Anchor test](figures/phase3_anchor_test.png)

**Figure 30.** Top: D = 12 everywhere. Bottom: the same, with nine 16 px windows of D = 0 (red squares). Left: the map. Middle:
BokehNet. Right: measured blur per patch.

**The tile model predicts blur well.** Predicting each calibration scene from the other three, its mean error is 1.89 px, against 3.35 px
from D alone and 4.48 px without correction (Figure 31). Its weak point is the middle band, which has data only up to D ≈ 20 and is
flat above D = 25.

![Tile model](figures/phase3_tile_model.png)

**Figure 31.** The three curves of the tile model. Left: the tile holds something sharp. Right: nothing in it is sharp.

**In the closed loop on the calibration scenes**, typical error in px (bias), on the planes every method measured:

| Wanted blur | Planes | No correction | Card-curve A | Anchor A | Tile-aware A |
| --- | --- | --- | --- | --- | --- |
| 2–13 px | 41 | 2.56 (−2.58) | 2.54 (−2.05) | **1.58** (+1.49) | 2.45 (+1.77) |
| 13–30 px | 28 | 6.58 (−7.04) | 5.79 (−4.43) | 3.19 (+3.19) | **2.85** (+0.36) |
| 30–56 px | 12 | **4.33** (−2.60) | 6.10 (+3.91) | 10.27 (+8.74) | 5.50 (+5.31) |

![Tiled closed loop](figures/phase3_tiled_closed_loop.png)

**Figure 32.** Measured against wanted blur on the calibration scenes, tiled, one mark per plane and lens setting.

- **The stuck planes are gone.** Without correction and with the card-curve A, many planes behind the focus come out at about 2 px. With
  anchors or the tile model they follow the wanted blur (Figure 32).
- **At 13–30 px the tile-aware A is best,** with almost no bias. The anchor A blurs about 3 px too much there.
- **At 30–56 px every correction overshoots.** This band is only the plane nearest the camera in each scene. It already shares its tiles with
  sharper planes, so BokehNet gave it almost the right blur, and raising D by 15–20% was too much. Because of this band, none of the three
  meets our rule.

> [!NOTE]
> **Didn't win: card-curve A, tiled.** One curve cannot serve two kinds of tiles: it leaves the stuck planes sharp and overshoots
> elsewhere. Final test: −19%, interval −35 to +13%. **Recommendation: keep, but short.** It is the natural first idea, and its failure
> explains why the tile rule matters.

> [!NOTE]
> **Didn't win: anchor A.** Final test: −29%, interval −54 to +12%. It overshoots by 2.65 px on average.
> **Recommendation: keep.** The anchor test is the cleanest evidence that the tile rule is causal: we add something sharp, and the blur appears.

> [!NOTE]
> **Didn't win: tile-aware A.** Final test: −10%, interval −39 to +42%, and worse than doing nothing at focus 4 m.
> **Recommendation: keep.** Tiled B is built on the tile model and is judged against this correction.

### 5.5 Correction B without tiles

**B names the right map better than A offline, but draws worse blur in the loop.**

**Offline, B beats A.** Given the measured blur of the validation runs, how close is the D each method names to the D that was really asked
for? Error of D in Genfocus units, 36 runs:

| | Scene-curve A | B | Change |
| --- | --- | --- | --- |
| weighted (the loss) | 0.855 | **0.728** | −15% |
| plain, all patches | 1.47 | **1.20** | −18% |
| plain, D = 0–8 | 0.83 | **0.73** | −12% |
| plain, D = 8–33 | 2.12 | **1.69** | −20% |

What B adds is smooth over large areas, not speckle (Figure 33), and it does not overfit: training and validation error end equal
(0.741 and 0.745).

![Validation samples](figures/phase4_val_samples.png)

**Figure 33.** Four validation runs, evenly spaced in the list: image, A, B, the true D, and what B added.

**In the loop, B loses to A** (Figure 34). Typical error in px (bias), on the 36 validation runs:

| Wanted blur | No correction | Scene-curve A | B | Runs where B wins |
| --- | --- | --- | --- | --- |
| 2–13 px | 1.28 (+1.28) | **0.76** (−0.13) | 0.98 (−0.02) | 9 of 21 |
| 13–30 px | 3.62 (+3.62) | **1.69** (+0.44) | 1.97 (−0.91) | 7 of 24 |
| 30–56 px | 10.53 (+10.53) | **3.75** (+0.50) | 5.32 (+0.19) | 10 of 23 |

(The numbers differ slightly from Section 5.3, because the set of patches valid in all outputs changes when B is one of them.)

![B in the loop](figures/phase4_closed_loop.png)

**Figure 34.** Measured against wanted blur on the validation scenes, for both A's and B.

**The cause is most likely the shrinking of Section 4.6.** When we feed B a clean blur, as the loop does, it asks for 1.0 unit of D too little at
D = 16–24 and 1.6 too little at D = 24–34, where A is within 0.1. The offline test feeds it the same noisy readings it was trained on,
and so hides the problem.

> [!NOTE]
> **Didn't win: B, first form (untiled).** Better offline (−18%), worse in the loop, and worse in the final test (1.57 against 0.89 px).
> **Recommendation: keep.** It is the best lesson of the project about evaluation: an offline score can improve while the thing a user gets
> becomes worse.

**The forward model finds almost nothing beyond the curve.** Trained on the same runs, it predicts the measured blur of the validation runs
hardly better than the curve alone:

| Error of the predicted blur | Forward model | Curve g alone |
| --- | --- | --- |
| weighted (the loss) | 1.63 | 1.68 |
| 2–13 px | 0.98 px | 1.16 px |
| 13–30 px | 2.54 px | 2.56 px |
| 30–56 px | 4.99 px | 4.93 px |

It explains about 3% of what the curve leaves. Inverted, it moves A's map by less than 1%, so we did not run a loop. Its training error
barely falls either, so this is not overfitting.

**Something is left to find, though.** In the final test every image was made with two seeds, and the two agree on the offset of the image
(correlation 0.79 after the scene-curve A, over 27 scene–lens pairs). So most of the per-run offset belongs to the scene and the lens, not to the
random seed. Our network, with a 256 px view and 204 training runs, did not learn to predict it.

> [!NOTE]
> **Didn't win: forward model B, untiled.** It equals the curve. **Recommendation: shorten** to one paragraph without the table. It
> supports the claim that the curve is enough in this mode, and it introduces the form that works with tiles.

### 5.6 Correction B with tiles

**With tiles the forward model clearly beats the correction it is built on, mostly by recalibrating it.**

**Offline,** the network predicts the measured blur of the validation runs 28% better than the tile model alone (weighted error 1.64
against 2.30). Little of this comes from the image: with the image blanked it still reaches 1.73. Multiplying the tile model by 1.09, with no
network at all, reaches 2.08.

**In the closed loop** (36 validation runs, 10,657 patches valid for every method), typical error in px (bias):

| Wanted blur | No correction | Tile-aware A | B |
| --- | --- | --- | --- |
| 2–13 px | **1.04** (0.00) | 2.97 (+2.97) | 1.27 (+1.06) |
| 13–30 px | 2.48 (−0.37) | 2.96 (+2.65) | **1.65** (+0.41) |
| 30–56 px | **2.80** (−0.92) | 9.45 (+9.43) | 4.95 (+4.38) |

![Tiled B in the loop](figures/phase4_closed_loop_tiled.png)

**Figure 35.** Measured against wanted blur on the validation scenes, tiled.

B meets our rule against the tile-aware A and wins in 62 of 68 comparisons (one per run and band). But the bar is low, because the
tile-aware A over-blurs on these varied scenes (Figure 35). Against doing nothing, B wins only at 13–30 px.

## 6. The final test on held-out scenes

**Setup.** Eight realistic scenes that no earlier step had used, each with four lens settings (focus 1.5 and 4 m, f/1.8 and f/2.8) and two
seeds: 64 images per method in each mode. The protocol was written and committed before the scenes were opened.

**Main number.** For each image, the median |r − r\*| over its valid patches, then the mean over seeds, lenses and scenes. Read with the same
ruler, Blender's own pictures score 0.08 px, so the errors below are BokehNet's.

**Intervals.** With eight scenes, chance matters. A *bootstrap* draws eight scenes from our eight, with repetition, 2,000 times, and
recomputes the result each time. The range that holds 95% of the results is the interval. If the interval of a change includes zero, the
improvement may be an accident of which scenes we chose.

**Success rule.** (1) The best A lowers the error by at least 30%. (2) Image similarity is not worse, by LPIPS, a distance between
images computed by a neural network that agrees with human judgement better than pixel differences do (0 = identical). (3) B beats A.

Figure 36 and the table below hold the main result, and Figure 37 shows the patches behind it.

![The final result](figures/paper/final_result.png)

**Figure 36.** The final test. Left: blur error over all valid patches. Right: the same error measured on objects only, and on the background
photo only.

| | Blur error, px [95% interval] | Change against none | Bias, px | LPIPS (objects) | Lights drawn as discs |
| --- | --- | --- | --- | --- | --- |
| **Without tiles** | | | | | |
| No correction | 2.28 [1.95, 2.59] | – | +2.50 | 0.096 | 20% |
| Card-curve A | 1.61 [1.28, 1.92] | −30% [−39, −22] | +1.73 | 0.094 | 18% |
| **Scene-curve A** | **0.89 [0.70, 1.11]** | **−61% [−68, −54]** | +0.51 | 0.097 | 17% |
| B (first form) | 1.57 [1.09, 2.10] | −31% [−53, −7] | −1.04 | 0.132 | 14% |
| **With tiles** | | | | | |
| No correction | 3.54 [2.54, 4.54] | – | −2.64 | 0.107 | 18% |
| Card-curve A | 2.87 [2.36, 3.33] | −19% [−35, +13] | −0.37 | 0.119 | 21% |
| Anchor A | 2.51 [1.86, 3.15] | −29% [−54, +12] | +2.65 | 0.119 | 16% |
| Tile-aware A | 3.19 [2.39, 3.99] | −10% [−39, +42] | +1.87 | 0.124 | 20% |
| **B (forward model)** | **2.25 [1.69, 2.89]** | **−36% [−52, −16]** | −0.14 | 0.109 | 19% |
| *Blender's picture* | *0.08* | | | | *97%* |

![Measured against wanted blur](figures/phase5_scatter.png)

**Figure 37.** Measured against wanted blur for the valid patches of all 64 images per method. The dense column at about 26 px is the
background photo at focus 1.5 m and f/1.8, whose wanted blur is that of a point at infinity.

### 6.1 Without tiles

**The scene-curve A holds up.** It lowers the error in every one of the eight scenes, and the interval excludes the 30% we asked for. The
card-curve A does about half as well. The gain is larger for the hard settings (focus 1.5 m: 3.62 to 1.19 px) than for the easy ones (4 m:
0.95 to 0.60 px).

**Image similarity does not move.** LPIPS stays within 0.003 for both A's. A pixel or two of blur is a large change for the ruler and a small one for
the eye (Figure 38).

**B loses again.** It is worse than the curve in five of the eight scenes, draws too little blur, and its images are further from Blender's.

![One scene](figures/phase5_once_untiled.png)

**Figure 38.** One test scene without tiles, one lens setting. Columns: sharp input (AIF), Blender (GT), no correction, card-curve A,
scene-curve A, B. Rows: the image, a close-up, and the wanted blur with the error per valid patch. Blender's small bright discs are gone in every
output.

### 6.2 With tiles

**The tile rule holds on scenes it was not found on.** Next to something sharp, patches get 105% of the wanted blur, the same number as on
the calibration planes. With nothing sharp in the tile, they get 68%. Without tiles the difference vanishes (Figure 39). The
effect is visible as rectangles in the blur maps (Figure 40). We made this check after seeing the results; it was not part of the protocol.

![The tile rule on the test scenes](figures/paper/tile_rule_test.png)

**Figure 39.** Uncorrected runs, valid patches that want 8 px or more. Boxes hold the middle half of the patches, and lines the middle
90%. The bands of q are those of Section 4.5.

![Blur maps](figures/paper/blur_maps.png)

**Figure 40.** Measured blur per valid patch on one test scene (living_room_corner, focus 1.5 m, f/1.8). Orange: tile edges. With tiles the wall
turns lighter exactly where the tiles that hold sharp objects end. Grey: patches that cannot be measured.

**Yet the tile corrections do not clearly help.** All three A's have intervals that include zero, and none reaches 30%. They lower the error
in five or six scenes, and clearly raise it in two, `desk_with_lamp` and `kitchen_counter`, where the plain model is already within 1.6 px. A likely
reason is the strength of the effect: the tile model learned from planes that got only 22% of their blur, while here the figure is
68%. It therefore corrects too much, which matches the positive bias (+1.87 px).

**B is the only correction clearly better than none.** It has almost no bias, and it beats the tile-aware A in all eight scenes (−29%,
interval −42 to −15%). It cannot be told apart from the anchor A (−10%, interval −33 to +27%).

**But its gain is mostly on the background.** The background photo holds 63% of the patches and has a single wanted blur per lens. There B
lowers the error by 32% (interval −46 to −10%). On objects the change is −6% (interval −48 to +56%), and the three A's are worse than no
correction. Without tiles there is no such split: the scene-curve A gains 55% on objects and 59% on the background.

![One scene, tiled](figures/phase5_once_tiled.png)

**Figure 41.** The scene of Figure 38 with tiles. Columns: sharp input, Blender, no correction, card-curve A, anchor A, tile-aware
A. Without correction the whole wall is about 11 px off.

**Anchors are cheap.** The windows are hard to see in the image (Figure 41). Compared with the card-curve A they are built on, they cost 0.01 dB of PSNR on the whole image and 0.36 dB on objects.

### 6.3 Point lights

Of the lights that a thin lens blurs to at least twice their size, Blender's picture shows 97% as discs by our measure. BokehNet's outputs show
14–21%, whatever the mode or the correction. This is a property of the model, not of the map.

### 6.4 Against the success rule

| | Without tiles | With tiles |
| --- | --- | --- |
| 1. Best A at least 30% better | **met**: −61% | not met: tile-aware A −10%, anchor A −29% |
| 2. LPIPS not worse (objects) | **met** for the scene-curve A: 0.097 against 0.096 | not met for the A's; B is level on objects (0.109 against 0.107) and better on the whole image (0.100 against 0.112) |
| 3. B beats A | not met: 1.57 against 0.89 px | **met** against the tile-aware A: −29% |

### 6.5 What the test covers

The numbers speak for **wanted blur up to about 30 px, mostly behind the focus plane**. Near surfaces tilt in depth, so few of their patches
pass the rule that wanted blur is nearly constant. Of about 380 valid patches per image, 23 lie in front of the focus. The
30–56 px band has patches in only 6 of 64 images, so we draw no conclusion about it.

## 7. Discussion

**Obedience is more than a gain error.** We hoped for a smooth curve that only needed inverting. We found one, and several effects that do
not fit it:

| Problem | Can a curve (A) fix it? | Did a network (B) help? |
| --- | --- | --- |
| Wrong size, same for all content | yes | not needed |
| Too much blur on varied scenes (untiled) | yes, if it is fitted on varied scenes | no |
| Offset of a whole scene (untiled) | no | no, although it repeats between seeds |
| Dead zone (mostly gone without tiles) | no | not tested apart |
| Dependence on the tile | only with anchors or a tile model, and then it overshoots | partly, mostly on the background |
| Point lights | no | no |

**Where the data came from mattered more than the model.** The same kind of curve, fitted on varied scenes instead of flat cards, halved the
error at large blurs. With tiles the lesson repeats: the tile model has the right rule, but its strength was learned on planes that are not
like real scenes.

**An offline win is not a win in use.** The first form of B named the requested map 18% better than A and still drew worse blur. Offline it read
noisy blurs, and in use it gets clean ones. Only the closed loop measures what a user gets.

**Predict the model, then invert it.** Learning what BokehNet does gave an honest answer twice: without tiles there is little to add to the
curve, and with tiles the tile model needs recalibration. The inverse network's better score told us neither.

**Tiles are an implementation choice, not a skill of the model.** The same weights without tiles do not show the rule at all. Untiled runs are also
about twice as fast (53 against 113 s per image on an A100), and we saw no artifacts at 1024 px.

## 8. Limitations

- **All data is synthetic.** BokehNet may behave differently on real photos.
- **Eight test scenes, and a background that is 63% of the patches.** This is why we report objects apart.
- **Blur up to 56 px in training, and about 30 px in the test.** Stronger lenses were not tested.
- **The tiled A's were developed on 4 calibration scenes** of flat planes, and they did not carry over as expected.
- **The tiled B was not compared with a refitted tile model.** Most of its offline gain comes from D and the tile, so a plain refit on varied scenes
  might give much of it.
- **One seed per run in the closed loops** of Section 5. The final test has two.
- **The anchor size was chosen on one card at one D**, and windows smaller than 16 px were not tried.
- **The ruler finds the best-fitting uniform disc.** If BokehNet's blur has another shape, r is an effective size.

## 9. Conclusion

BokehNet does not draw the blur its map asks for, but much of the error is regular enough to correct from outside.

- **Without tiles** it blurs too much. One curve fitted on varied scenes removes 61% of the error on scenes it never saw, and
  networks that see the image add nothing to it.
- **With tiles** the blur of a region depends on what else is in its tile. This costs 55% more error than the untiled mode (3.54 against
  2.28 px), and the best tiled correction only gets back to the untiled model *without* correction (2.25 px).
- **Point lights** are out of reach of any correction that only changes the map.

**Advice for a user:** run BokehNet without tiles whenever memory allows, and apply the scene-curve A. If tiles are needed, use B, and expect the
gain on large surfaces rather than on objects.

**Future work.** Refit the tile model on varied scenes, to see how much of tiled B's gain is recalibration. Find what sets the offset of a scene,
since it repeats between seeds. Test on real photos and on stronger lenses.

## References

1. Tuan Mu, C.-W., Huang, J.-B., Liu, Y.-L. *Generative Refocusing: Flexible Defocus Control from a Single Image.* ICLR 2027, arXiv:2512.16923.
2. *AnyBokeh: Physics-Guided Any-to-Any Bokeh Editing with Optical Fingerprint Transfer.* arXiv:2606.31959, 2026.
3. Potmesil, M., Chakravarty, I. *A Lens and Aperture Camera Model for Synthetic Image Generation.* SIGGRAPH 1981.
4. Peng, J. et al. *BokehMe: When Neural Rendering Meets Classical Rendering.* CVPR 2022.
5. Black Forest Labs. *FLUX.1-dev.* 2024.
6. Lipman, Y. et al. *Flow Matching for Generative Modeling.* ICLR 2023.
7. Hu, E. et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
8. Tan, Z. et al. *OminiControl: Minimal and Universal Control for Diffusion Transformer.* ICCV 2025.

## Appendix A: where the numbers come from

| Section | Source |
| --- | --- |
| 4.2 ruler validation | [phase1.md](checkpoints/phase1.md) |
| 4.3, 5.1 response curves, lights | [phase2.md](checkpoints/phase2.md), [phase2_sweep.md](experiments/phase2_sweep.md), [phase2_probe_round2.md](experiments/phase2_probe_round2.md), the curve files in `reports/response/` |
| 5.2 tile rule | [tiled_correction_analysis.md](experiments/tiled_correction_analysis.md), [phase3_closed_loop_once.md](experiments/phase3_closed_loop_once.md) |
| 4.4, 4.5, 5.3, 5.4 Correction A | [phase3.md](checkpoints/phase3.md) |
| 4.6, 5.5, 5.6 Correction B | [phase4.md](checkpoints/phase4.md) |
| 6 main table | [phase5_table.md](phase5_table.md) |
| 6 objects against background, per scene, tile rule, seeds | [phase5_extra_checks.md](phase5_extra_checks.md) |
| 6 protocol | [phase5.md](checkpoints/phase5.md) |

## Appendix B: the names

| Name | What it does | Mode | Name in the code |
| --- | --- | --- | --- |
| No correction | asks for D = r\*/2 | both | `none` |
| Card-curve A | inverts the curve measured on flat texture cards | both, one curve each | `A_card` |
| Scene-curve A | inverts a curve fitted on the varied train scenes | untiled | `A_scene` |
| Anchor A | card-curve A, plus a 16 px sharp window in every tile | tiled | `A_anchor` |
| Tile-aware A | inverts the tile model: blur from D and the tile's lowest D | tiled | `A_tileaware` |
| B, first form | network that guesses D from the blur and the image, added to the scene-curve A | untiled | `B` (untiled) |
| B, forward model | network that predicts the blur, inverted in use, starting from A | tiled in the final test | `B` (tiled) |
