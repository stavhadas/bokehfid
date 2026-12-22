# Does the Model Draw the Blur We Ask For?

**Measuring and correcting the defocus response of a diffusion-based refocusing model**

*Working paper, 2026-12-20. Authors: [names to fill in]. A recap of the project while jobs are running.
Results marked **pending** do not exist yet.*

## Abstract

Genfocus adds lens blur to a sharp photo with BokehNet, a 12-billion-parameter diffusion model. A
*defocus map* tells BokehNet how much blur to draw at every pixel. The original paper does not test
whether the model draws the amount it was asked for. We measure this against exact ground truth from
Blender, with a blur "ruler" that has a median error of 0.1% on textured surfaces.

In its default tiled mode, BokehNet draws about 15% too little blur on texture. Small requests
(below 8 map units) fall in a dead zone, where a region is either blurred or left sharp. Point lights
are never turned into discs. Our first correction, the inverse of the measured curve, helped only a
little in a realistic loop. The cause was tiling: denoising the image in separate tiles breaks the link
between the map and the blur. Without tiles, and without any correction, the mean error on that scene
drops from 9.2 to 3.0 px. This is one scene, one lens setting and one seed.

On four calibration scenes with six lens settings each, the median error fell from 2.6 px with tiles to 1.0 px
without. But on 120 more varied training scenes the untiled mode also fails: it draws about 17 to 27% too much
blur. The two modes therefore go wrong in different ways, and we correct both. With tiles, the blur is
right only where the same tile also holds something sharp. Without tiles, a correction from the untiled curve
removes most of the bias on the calibration scenes (+0.7 to −0.2 px). Still pending: a correction that knows
the tiles, the learned correction, and the final evaluation on locked test scenes.

## 1. Introduction

Ask BokehNet for a blur circle 23 px wide, and you may get 3 px (Figure 1).

![The question in one picture](figures/paper/question.png)

**Figure 1.** One textured plane, 11.8 m away, with the lens focused at 1.5 m. Left: the sharp input.
Middle: Blender's lens. Right: BokehNet, tiled and uncorrected, asked for the same blur.

This matters beyond photography. Generative models are steered by *conditions*: a text prompt, a depth
map, a mask. How well the output obeys the condition is hard to measure for text. A defocus map is
different, because it holds one number per pixel, so obedience can be measured in pixels.

**Our approach is predistortion.** Imagine a printer that prints every page 10% too small. You can
repair the printer, or you can send it an enlarged file. We do the second: BokehNet stays frozen, and
we change the map before it enters the model (Figure 2).

![The system](figures/paper/system.png)

**Figure 2.** The system. The scene's depth and a chosen lens give the blur we want, r\*. A correction
module turns r\* into the map D to ask for. BokehNet draws, and the ruler measures the result, r.

We study two corrections:

- **Correction A** inverts the measured response curve. It involves no learning.
- **Correction B** is a small network that starts from A and also looks at the image.

**What we have so far:**

1. A ruler for blur size, validated on renders with a known answer.
2. Response curves for BokehNet on texture, with and without tiles.
3. Four ways in which BokehNet departs from a lens: the dead zone, point lights, tiling, and too much blur
   without tiles.
4. A test of Correction A without tiles: it removes the bias at large blurs, and changes little elsewhere.

**Three symbols are used throughout:**

| Symbol | Meaning | Unit |
| --- | --- | --- |
| r\* | the blur we want: the diameter of the blur disc | px, in a 1024 × 1024 image |
| D | the value we put in the defocus map | Genfocus units, 0 to 100 |
| r | the blur we measure in the output: also a diameter | px |

## 2. Related work

**Generative refocusing.** Genfocus [1] first restores a sharp image, then draws new blur with
BokehNet. Its evaluation covers how realistic the result looks, and whether asking for more blur gives
more blur. It does not check the amount. AnyBokeh [2] is concurrent work on physics-guided blur editing.

**Classical blur rendering.** The thin-lens blur model goes back to Potmesil and Chakravarty [3].
BokehMe [4] combines a classical renderer with a neural one. It is the simulator behind Genfocus's
training data, so its definition of the blur value tells us what the units of D should mean.

**The generator and its control.** BokehNet builds on FLUX.1-dev [5], a model trained with flow
matching [6]. It is specialised with LoRA [7] and receives its conditions as in OminiControl [8].

**What is different here.** As far as we know, nobody has measured the blur size such a model draws
against the size it was asked for. We also correct the model through its condition. Retraining
it is not an option, because the Genfocus training code is not released.

## 3. Background

### 3.1 Thin lens: how much blur is correct?

A lens collects a cone of light from each point and bends it back together. If the point lies on the
focus plane, the cone closes exactly on the sensor. Otherwise the sensor cuts the cone where it is
still open, and the point becomes a disc (Figure 3). The diameter of that disc is our measure of blur.
It is called the *circle of confusion*.

![Light cones](figures/paper/lens.png)

**Figure 3.** Why out-of-focus points become discs (not to scale).

For focal length f, f-number N, focus distance S₁ and object distance S₂, the diameter is

$$
r^* = K \cdot \left| \frac{1}{S_1} - \frac{1}{S_2} \right|, \qquad K = \frac{f^2}{N \cdot \text{pixel size}}
$$

**Blur is linear in 1/distance, not in distance.** Objects close to the camera blur quickly, while far
objects level off (Figure 4).

**Example.** With f = 50 mm, f/1.8 and a 36 mm sensor, K is 39.5 px·m. Focus at 1.5 m:

- an object at infinity gets 39.5 · (1/1.5 − 0) = **26.3 px**;
- an object at 0.5 m gets 39.5 · (1/0.5 − 1/1.5) = **52.7 px**.

![Blur against distance](figures/paper/blur_vs_depth.png)

**Figure 4.** Wanted blur for a lens focused at 1.5 m. The same curves become straight lines when drawn
against 1/distance.

**A detail we learned from our own data.** The textbook formula has an extra factor S₁/(S₁ − f), because
a real camera moves its sensor to focus. Blender does not. At 1.5 m the difference is 3.4%. Blender is
our ground truth, so we follow Blender.

### 3.2 BokehNet: how the map enters the model

**Generation.** A flow-matching model starts from random noise and moves it towards an image in small
steps, 28 in our case. The random *seed* fixes the starting noise. The same seed and inputs give the
same image, and other seeds show how much the output varies.

**Specialisation.** FLUX.1-dev is a general text-to-image model. *LoRA* adds small trainable matrices
to its frozen weights, and BokehNet is such an add-on.

**Conditioning.** The sharp image and the defocus map are both encoded into *tokens*, each covering
16 × 16 px (Figure 5). The transformer reads these tokens next to those of the image it is generating.
So the map is treated like a picture, and nothing in this design guarantees that a value of 20 gives
a blur of a fixed size.

![How BokehNet works](figures/paper/bokehnet.png)

**Figure 5.** BokehNet's inputs and output. In the map, brighter means more blur.

**From depth to map.** Genfocus computes

$$
D = \left| K_G \cdot \left( \frac{1}{\text{depth}} - \frac{1}{\text{focus depth}} \right) \right|
$$

where K_G sets the blur strength. It then divides D by 100 and clips the result to the range 0 to 1.
Two consequences:

- A request above 100 is silently cut to 100.
- The absolute value removes the sign, so the map cannot say whether a pixel lies in front of or behind
  the focus plane.

**Units.** The Genfocus code does not say whether D is a radius or a diameter. In BokehMe the value is
a disc *radius*, and our measurements agree (Section 5.1.1). So to get a diameter r\*, a user should ask for
**D = r\*/2**. We call this "no correction", and a perfectly obedient model would give r = 2D.

**Tiling.** At 1024 px, Genfocus by default cuts the image into 9 overlapping tiles of 512 px. At every
step it denoises each tile separately and then blends them. A tile sees only its own piece of the map
(Figure 6). This detail became central in Section 5.2.1.

![The nine tiles](figures/paper/tiles.png)

**Figure 6.** A map of five planes, and what each tile sees of it. Only the left tiles of the two lower
rows contain plane 1, which is almost in focus. The top-left tile holds only plane 4 and background.

### 3.3 Fitting a curve and reading it backwards

The *response curve* g answers "if I ask for D, how much blur do I get?": r = g(D). We fit it in two ways.

- **Isotonic regression** assumes only that more D never gives less blur. Wherever neighbouring
  averages go down, it replaces them with their shared mean (Figure 7). It follows any rising shape, but
  also some of the noise.
- **A line with a ceiling**, r = min(a·D + b, s), assumes much more. In return it summarises the model in
  three numbers: gain a, offset b and saturation s.

![Isotonic regression step by step](figures/phase2_step5_concepts/03_pava_steps.png)

**Figure 7.** Isotonic regression on toy data: pool neighbours that go down until none are left.

**Predistortion** uses the curve backwards. To get r\*, find r\* on the vertical axis and read off the D
that produces it: D = g⁻¹(r\*). Figure 8 shows this for 20 px. Without correction we ask for D = 10 and
get about 17.5 px. The curve says that D = 11.2 gives 20 px, so we ask for 11.2.

![Predistortion](figures/paper/predistortion.png)

**Figure 8.** Correction A on the measured tiled curve.

This works only where the curve rises, and only if blur really is a function of D. The second
condition turned out to be the harder one.

## 4. Method

### 4.1 Data: three groups that never mix

All scenes are made in Blender from free CC0 assets, so depth and correct blur are known exactly.

| Group | Content | Used for |
| --- | --- | --- |
| Calibration | 3 point-light boards, 4 scenes of textured planes, 4 full-frame texture cards | the ruler, the curve, Correction A |
| Training | 120 random scenes (102 train, 18 validation) | Correction B |
| Test | 8 realistic scenes | final evaluation only: **locked** |

![Example scenes](figures/paper/data.png)

**Figure 9.** Calibration and training scenes. The dots of the point boards are enlarged here, to stay
visible. Test scenes are not shown, because they stay locked until the final evaluation.

### 4.2 The ruler: reading a blur size off an image

BokehNet returns an image, not a number. On texture there is no disc to measure, so we ask an indirect
question: *which disc blur turns the sharp input into this output?*

1. Blur the sharp image with discs of many diameters, from 0 to 220 px.
2. Compare each result with BokehNet's output inside a small box. First fit a brightness gain and offset
   per colour channel, so that a small colour shift does not count as blur.
3. The diameter with the smallest error is r (Figure 10).

![The ruler at work](figures/paper/ruler.png)

**Figure 10.** A real reading (bark, D = 8, tiled). The trial of 16.4 px looks like BokehNet's output,
and the error curve has its minimum there.

**Confidence** tells us whether to trust a reading:

$$
\text{confidence} = 1 - \frac{\text{smallest error}}{\text{median error over all trials}}
$$

A deep, clear dip gives a value near 1. If the box has no texture, every trial fits about equally well
and the value is near 0. Two rules follow:

- We keep readings with a confidence of at least 0.7.
- If the best trial is the largest one, the box has been blurred flat and the true blur could be
  anything above it. We record such a reading as unmeasurable.

All comparisons are made in *linear light*. Blur averages light, while PNG files store brightness on a
curve made for human vision.

**For point lights** the ruler is simpler. It counts the pixels brighter than half the disc's level, and
converts that area into a diameter.

**Is the ruler right?** We tested it on Blender's own lens renders, where the formula gives the answer
(Figure 11). For blurs of 4 px and more, the median error is **0.1% on texture** and **2.9% on points**.
Our target was 5%. Below about 1.4 px the ruler cannot tell blur from sharpness.

![Ruler validation](figures/phase1_ruler.png)

**Figure 11.** 3,768 measurements on Blender renders. Left: measured against expected. Right: relative
error. The points at −50% are blurs of about 1.4 px or less, which read as zero.

*Source: [phase1.md](checkpoints/phase1.md), [measurement_method.md](measurement_method.md).*

### 4.3 Probing BokehNet

To measure the curve we ignore depth and design the maps ourselves. One image can then test several
values of D at once. Figure 12 shows the first such run.

![A probe run](figures/phase2_probe_round1/card_sheet.png)

**Figure 12.** One probe run on bark (tiled). Each cell of the map asks for its own D. The labels show
"requested D / measured r".

**Two map types** (Figure 13):

- **Grid maps** have 3 × 3 cells with D between 0 and 40. We measure only the central 101 px of each cell,
  because a strong neighbour's blur can spill up to about 100 px across the border.
- **Constant maps** ask for one D everywhere, between 50 and 100. They allow boxes of 261 px, which large
  blurs need. A 101 px box blurred by much more than 100 px is just flat colour.

![Grid and constant maps](figures/phase2_sweep/map_types.png)

**Figure 13.** The two map types. The ruler measures inside the yellow boxes.

**The sweep** has 50 runs: 4 textures (bark, brick, cobblestone, denim), each with

- 2 grid layouts × 3 seeds;
- 4 constant maps, with one seed each;
- plus, on two of the textures, a comparison of tiled and untiled runs.

**Layout and seed play different roles.** The layout decides which cell gets which D, and the seed
decides only BokehNet's noise. Three seeds of one layout repeat the same request, so their spread is
the model's own randomness. We average them first, because three repeats are not three independent
pieces of evidence. After the confidence rule, 287 of 349 readings remain, giving 160 averaged cells.

> **Why we changed: no point lights in the curve.** The plan was to measure the curve on point lights
> too. BokehNet never turned them into discs, so there was nothing to fit (Section 5.1.1). The curve, and
> everything built on it, comes from texture only.

*Source: [phase2.md](checkpoints/phase2.md), [phase2_sweep.md](experiments/phase2_sweep.md).*

### 4.4 Correction A: four choices

Inverting a curve sounds automatic, but four cases need a decision. We fixed all four before seeing any
corrected output.

**1. Which curve in the dead zone?** This is the important choice. Below D = 8 some regions blur and
others stay sharp. Of the 102 combinations of plane and lens setting in our calibration scenes, 43% want
a blur in this range. We compared three curves (Figure 14):

- **a** uses only D ≥ 8, and never asks for less than 8;
- **b** averages blurred and sharp regions;
- **c** uses only the regions that did blur.

![The three options](figures/phase3_step1_options.png)

**Figure 14.** Left: what each option asks for. Right: the measured cells behind it, in two groups.

Suppose we want 6 px:

| Option | asks for D | if the region blurs | if it stays sharp |
| --- | --- | --- | --- |
| no correction | 3.0 | about 6 px | 2–3 px |
| a | 8.0 | about 13 px, twice too much | rare |
| b | 5.2 | about 9 px, too much | 2–3 px |
| **c (chosen)** | 3.1 | about 6 px, correct | 2–3 px |

Option b is right on average, but no region looks like the average. Option c gives the right size
whenever BokehNet blurs at all, and accepts that some regions stay sharp. We also fitted each curve on
three textures and scored it on the fourth. The expected error over all 102 cases was:

| No correction | a | b | c |
| --- | --- | --- | --- |
| 3.68 px | 6.90 px | 3.39 px | 3.28 px |

This rules out a, but does not separate b from c. We chose c for its clear meaning: it keeps "wrong
size", which A can fix, apart from "no blur at all", which A cannot.

**2. Isotonic curve or line?** On held-out textures they tie (3.28 against 3.30 px). We use the isotonic
curve, because the line misses the shape at larger blurs.

**3. Flat steps.** Where isotonic regression gives several D the same r, we take the middle D.

**4. Unreachable blurs.** Above the top of the curve we ask for D = 100. Below 2.2 px, the blur BokehNet
leaves even at D = 0, we ask for 0.

![Curve and inverse](figures/phase3_inverse.png)

**Figure 15.** The tiled curve c, and Correction A as its mirror image.

*Source: [phase3.md](checkpoints/phase3.md), Step 1.*

### 4.5 Correction B: a network that sees the image

> **Scope.** We plan B for both modes, as two separately trained networks. This section describes the untiled one,
> whose first data exists. A tiled B would need its own data (about 11 GPU-hours) and an input that shows where the
> tiles are.

**Why a network?** A gives the same answer for every image. If BokehNet's error depends on texture or on
the surroundings, only a module that sees them can fix it.

**How it learns.** We cannot train through BokehNet, because it is too large and our ruler is not
differentiable. Instead we collect pairs of "asked for D, got r" and train the network backwards: given
r, guess the D that caused it. When we use it, we put in the blur we want instead (Figure 16).

![Learning the inverse](figures/paper/learn_inverse.png)

**Figure 16.** Collecting data, training and using Correction B.

**Training scenes.** Each has 5 to 10 objects, up to about 15 m away. About half are detailed models and
half are simple textured shapes, with varied walls, floors and light. The scenes are collages rather than
rooms, because what matters is variety in texture and depth. Validation scenes use their own textures,
models and lighting images, since the test scenes will also contain only unseen assets.

**Collecting pairs.** Every scene gets 3 random cameras, so 360 untiled BokehNet runs. The focus is
always on a visible surface. The cameras differ in the largest D of their map:

| Cameras | Largest D in each map | Runs | Status |
| --- | --- | --- | --- |
| 1 and 2 | 10 to 33 | 240 | done: B trains on these |
| 3 | 33 to 100 | 120 | collected for the optional large-D stage only |

**The range B covers.** B trains and is judged only on D ≤ 33, the range our lenses need: their largest
blur, 56 px, takes D ≈ 25 without tiles and ≈ 33 with them. The final test stays in the same range. We
briefly planned to let B learn the whole range BokehNet accepts, because nobody has tested A above 33,
but no test of ours reaches it, and the readings there are unreliable. Larger D is an optional last
stage (Phase 6 of the tutorial) that re-renders the test scenes with stronger lenses. Stronger lenses do
need it.
On our first two scenes, untiled BokehNet drew about 2.2–2.9 px per unit of D, so D = 100 could mean a
disc of 220 to 290 px. The untiled curve has no reliable reading at D = 100, so we
may lower the limit to 80. Large D brings three problems:

1. **Near depth edges, the ruler goes wrong.** A disc of 150 px mixes light from everything within 75 px.
   If that includes another depth, no single disc fits. In simulated scenes with known blur, readings
   at D = 60–80 were typically 4–21 px off, and sometimes more than 100 px.
2. **Large D would rule the training.** Being 10% off costs 10 units at D = 100, but only 1 at D = 10.
3. **Few patches can be trusted.** At large D, mostly walls and big surfaces are left. We expect at most 65
   patches per run at D = 33–60 and 48 at D = 60–100, against more than 200 at D = 8–33.

The *disc rule* below answers the first problem, and the loss answers the second. For the third, we
report every range of D separately, so a failure in one cannot hide behind the others.

We measure r in 64 px patches, on a 31 × 31 grid. A patch counts as *valid* if

- its confidence is at least 0.7,
- its best trial blur is not at the end of the range (340 px),
- D is almost constant inside it, varying by at most 5% of its mean (or 0.25, if that is larger), and
- **the disc rule:** D is also almost constant around it, as far as its own blur reaches. It may range
  over 10% of the patch's D (or 1 unit).

In the same simulation, readings that pass were typically within 1 px up to D = 33, and about 6 px off (4%
of the blur) at D = 60–80. The price is about a third of the patches, mostly on small or tilted objects.

**The network** predicts only a change to A:

$$
\hat{D} = g^{-1}(r) + \text{scale} \cdot \text{U-Net}(r, \text{image})
$$

It works at 256 × 256 (Figure 17). A *U-Net* first shrinks the image to collect context, then
enlarges it again, with skip connections that bring back detail. The learned scale starts at 0.1, so
training starts close to A.

![The network](figures/paper/unet.png)

**Figure 17.** Correction B: a U-Net whose output is added to Correction A.

**The loss** is the mean weighted error of the guess over valid patches, plus a smoothness term:

$$
L = \text{mean}\left( |\hat{D} - D| \cdot \frac{8}{\max(D, 8)} \right) + \lambda \cdot \text{TV}(\hat{D})
$$

Up to D = 8 the weight is 1. Above it, being 10% off costs the same at every D. The price is that large D
is fitted less exactly in absolute units.

TV, *total variation*, is the mean jump between neighbouring pixels. A larger λ gives a smoother map.

**Fixed before seeing results:**

- λ is chosen from 0, 0.01 and 0.1 by the weighted error of D̂ on validation scenes.
- B is compared with A on the same patches, separately for D = 0–8 and 8–33. The ranges 33–60 and 60–100
  belong to the optional large-D stage. If B does not beat A there, we say so and use A.
- Beyond the largest blur it was trained on, B hands over to A.

**How to read the network.** If BokehNet's error did not depend on the image, the U-Net would have
almost nothing to add, and B would equal A. If its addition changes between textures at the same r, it is
really using the image. If the addition only follows r, a better curve would do the same job.

*Source: [phase4.md](checkpoints/phase4.md).*

## 5. Results

The results follow the four stages of the project. Each stage looks at the **tiled** mode (the Genfocus default)
first, then at the **untiled** mode, and then compares them.

| Stage | Tiled | Untiled |
| --- | --- | --- |
| 1. Response curve (5.1) | done: about 15% too little blur | done: 8–16% too much at D = 8 to 30 |
| 2. No correction, 4 scenes (5.2) | mean error 4.48 px | mean error 1.49 px |
| 2. Correction A (5.2) | one scene only: 9.2 → 7.2 px | the same 4 scenes: 1.49 → 1.22 px |
| 3. Correction B (5.3) | no data yet | 240 runs collected, not trained |
| 4. Final evaluation (5.4) | *pending* | *pending* |

The two results for Correction A come from different tests, so don't compare them with each other.

### 5.1 Stage 1: the response curve

Here we ask for a known D on flat cards and measure the blur that BokehNet draws.

#### 5.1.1 Tiled: about 15% too little blur

**BokehNet follows its map on texture, but draws less than it was asked for** (Figures 18 and 19).

![The response curve](figures/phase2_response.png)

**Figure 18.** Top: measured blur against requested D, tiled. The dotted line is perfect obedience.
Middle: the share of regions that blurred. Bottom: the spread over 3 seeds.

| D | 8 | 12 | 20 | 30 | 40 | 50 | 65 | 80 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r (px) | 13.2 | 21.8 | 34.7 | 51.7 | 65.8 | 92.7 | 111.8 | 129.8 | 165.5 |
| r / 2D | 0.82 | 0.91 | 0.87 | 0.86 | 0.82 | 0.93 | 0.86 | 0.81 | 0.83 |

- **D is a radius.** From D = 8 up, the measured r is much closer to 2D than to D.
- **The gain is too low.** The fitted line is r = 1.70·D + 0.3, with R² = 0.975. A slope of 2 would be
  perfect, so the model draws about 85% of the requested blur.
- **There is no ceiling.** The blur keeps growing up to D = 100, the largest value the code accepts.
- **The error is systematic.** The median spread between seeds is 0.63 px, while the shortfall is 5 px at
  D = 20 and 14 px at D = 40. That makes a correction worthwhile.
- **Texture matters a little.** Cobblestone lies about 5 px above the shared curve and bark about 5 px
  below. One curve cannot remove this.

![One texture as D grows](figures/paper/texture_strip.png)

**Figure 19.** The centre of the bark card under constant maps (tiled, seed 0). At D = 10, a request for
20 px, the bark stays almost sharp. At D = 100 it is too flat to measure.

**Known weak spot.** Values up to D = 40 come from grid maps, and values from 50 up from constant maps.
At the same D, constant maps give about 8% more blur. Part of the rise between 40 and 50 is therefore
the change of map type. Our calibration scenes never need the part of the curve above 40.

**The dead zone: small requests are all or nothing.** Below D = 8, the blur depends on the rest of the map. The measurements do not scatter around a curve.
They form two groups: regions blurred to roughly 2D, and regions left sharp at about 2 px (Figure 20).

![Low D readings](figures/phase2_sweep/low_D_cells.png)

**Figure 20.** Each dot is one cell, with its spread over 3 seeds. The short bars show that the split is
not random noise.

Figure 21 shows the clearest case. The same patch of bark asks for D = 4 in both runs, and only the
other eight cells differ. It is blurred to 7.3 px in one run and stays sharp in the other.

![Same cell, two maps](figures/phase2_sweep/low_D_context.png)

**Figure 21.** The top-left cell asks for D = 4 in both images. Labels: "requested D / measured r".

A fitted logistic curve gives a 50% chance of blurring at D ≈ 4.3 and 95% at D ≈ 9.6. We looked
for a simple rule, such as "a cell blurs when its neighbour has a large D", and found counter-examples.

**Our reading:** BokehNet seems to treat a small D as "this is the part in focus", unless something else
in the map says otherwise. That would fit its training, if every training map contains a focused region.

**Consequence:** no inverse curve can fix this, since the same D can give two results. Correction B sees
the whole map and might do better.

**Point lights are sharp or erased, never a disc.** BokehNet did not turn a single light into the disc a lens
would make. We tried lights of 2.5, 8 and
16 px, on black and on dark grey backgrounds (Figures 22 and 23).

![Growth and survival of lights](figures/phase2_probe_round2/points_growth_survival.png)

**Figure 22.** Left: how much the surviving lights grew, against what a lens would do. Right: how many
lights were still there.

![Close-ups of lights](figures/phase2_probe_round2/board_16px_black_regions.png)

**Figure 23.** Lights of 16 px on black, sorted by D. Survivors keep roughly their size. In windows marked
"failed" the light is gone, and only amplified background remains.

- **Survivors hardly grow.** The largest growth is 8 px, where a lens would add 46 px.
- **Strong requests erase lights.** On black, the 2.5 and 8 px lights all disappear from D = 6 up.
- **With D = 8 everywhere, most small lights pass through unblurred:** 29 of 38 survive at 2.3 px, where
  a lens would give about 16 px.

**A related artefact.** On a flat grey background, BokehNet prints the map itself as brightness (Figure
24). The background rises from 0.05 to about 0.40 in linear light at D = 40. On texture this does not
happen.

![The map printed as brightness](figures/phase2_probe_round2/board_16px_grey_sheet.png)

**Figure 24.** Lights on grey. The cells of the map (top right) appear in the output (bottom left).

**Consequence:** bright highlights are what makes bokeh recognisable, and no map we tried produces them.
We report this as a limit of any correction that only changes the map. These runs used one seed.

*Source: [phase2_probe_round2.md](experiments/phase2_probe_round2.md).*

**A map without anything sharp.** With one D everywhere, the tiled blur starts late (Figure 25). Two textures, seed
0, nine regions per run:

| D everywhere | Perfect | Bark: range (median) | Brick: range (median) |
| --- | --- | --- | --- |
| 10 | 20 px | 2–8 px (6) | 2–10 px (6) |
| 12 | 24 px | 2–15 px (8) | 3–18 px (13) |
| 15 | 30 px | 20–27 px (24) | 24–26 px (25) |
| 18 | 36 px | 28–34 px (31) | 31–34 px (32) |
| 22 | 44 px | 36–43 px (41) | 40–44 px (42) |
| 30 | 60 px | 53–60 px (57) | 53–59 px (56) |

![Tiled constant maps](figures/tiled_gap.png)

**Figure 25.** One D everywhere, tiled. Each dot is one region. Three bark readings at D = 12 failed the
confidence rule and are left out.

- **From D = 15 up, the model obeys well:** 80 to 95% of the perfect blur, and the two textures agree.
- **At D = 12, the same request gives sharp and blurred parts in one image.** On both textures the top left stays at
  2 to 3 px, while the bottom right gets 15 to 18 px. So blurs below about 20 px cannot be requested reliably
  when nothing in the tile is sharp.

#### 5.1.2 Untiled: about 8 to 16% too much blur

We repeated the sweep without tiles: 40 runs, same maps, seeds and fitting choices. The readings
are in Section 5.1.3, next to the tiled ones.

- **The sign of the error flips.** From D = 8 to 30 the model draws about 8–16% too much blur. With tiles it was
  about 15% too little.
- **The dead zone is almost gone.** Half of the regions blur at D ≈ 1.2, against 4.3 with tiles.
- **Above D = 50 the curve is a rough guide.** Single regions at D = 80 read between 141 and 296 px.
- **At D = 100 nothing could be measured.** None of the 36 readings passed the confidence rule.

**A seam in the curve.** Between D = 40 and 50 it jumps from 80 to 134 px, where we change from grid to
constant maps. Phase 2 had a few untiled constant maps on bark and brick. Together with the new ones they
give about 2.45 px per unit at D = 30, 50 and 65, with no jump. So most of the jump comes from the map type.
Our lenses need at most D = 25, so this does not affect them.

#### 5.1.3 Side by side

The two modes err in opposite directions (Figure 26).

![The untiled curve](figures/phase3_untiled_curve.png)

**Figure 26.** The untiled response curve against the tiled one. Right: the range our lenses need.

| D | 2 | 4 | 8 | 12 | 20 | 30 | 40 | 50 | 65 | 80 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tiled, r (px) | 4.5 | 7.2 | 13.2 | 21.8 | 34.7 | 51.7 | 65.8 | 92.7 | 111.8 | 129.8 |
| untiled, r (px) | 4.9 | 9.1 | 18.6 | 25.8 | 43.1 | 68.2 | 80.0 | 133.9 | 167.4 | 209.2 |
| tiled, r / 2D | 1.12 | 0.90 | 0.82 | 0.91 | 0.87 | 0.86 | 0.82 | 0.93 | 0.86 | 0.81 |
| untiled, r / 2D | 1.21 | 1.14 | 1.16 | 1.08 | 1.08 | 1.14 | 1.00 | 1.34 | 1.29 | 1.31 |

Both curves use only regions that blurred. Below D = 8, many tiled regions stay sharp and are not in this table.

**One map, two outputs.** Under a constant map, untiled blur was about 1.3 times
the tiled blur at D = 30 and 1.5 times at D = 65. With D = 10 everywhere on brick, tiled boxes ranged from
2 to 10 px, while untiled boxes were all 12 to 13 px (Figure 27).

![D = 10 everywhere](figures/phase2_sweep/const10_tiling.png)

**Figure 27.** Brick with D = 10 everywhere. Left: tiled, almost unchanged. Right: untiled, evenly blurred.

### 5.2 Stage 2: Correction A in realistic scenes

Here we use BokehNet like a camera, in a *closed loop*: take textured planes at known depths, choose a lens, compute
r\*, run BokehNet with and without Correction A, and measure the result.

- **One scene first:** five planes, focused at 1.5 m with f/1.8, in both modes. Blender's own render matched r\* to
  within 0.1 px on all five planes, so the setup is sound.
- **Then 4 scenes with 6 lens settings each,** with one seed. Of 102 planes, 96 could be measured. Blender's renders
  matched r\* with a median error of 0.02 px. Tiled runs were included here only without correction.

#### 5.2.1 Tiled: blur depends on what else is in the tile

**On the first scene, Correction A helped only a little.** The mean error fell from 9.2 to 7.2 px. From the probe
data we had predicted about 3.3 px with A. One plane was fixed, two stayed sharp, and two got far too
little blur at values of D where the curve had looked reliable.

![Tiled result](figures/phase3_once/patches_tiled.png)

**Figure 28.** Correction A, tiled. Left: the request, with tile edges. Right: measured blur per patch.
Plane 4 wants 23 px and gets 7. Plane 3 loses blur from left to right, as it passes into another tile.

**The hypothesis.** The tile that covers plane 4 contains only that plane and background, so nothing in it
is sharp. Perhaps BokehNet takes the lowest D *in each tile* as "in focus", and then leaves plane 4 nearly
sharp. Plane 3 fits too: its left part shares a tile with the nearly focused plane 1, and blurs more.

**The test.** We ran the same maps and seed again without tiles. Before the run we wrote down
what would count as evidence:

| Check (no correction) | Tiling is the cause if | Tiled | Untiled |
| --- | --- | --- | --- |
| Plane 4 (wants 23.0 px) | about 15 px or more | 2.9 px | **21.3 px** |
| Plane 3, left / middle / right | about equal | 13.4 / 11.7 / 10.8 px | **16.9 / 16.6 / 16.7 px** |

Both checks point to tiling.

**The tile rule, on all 4 scenes.** That test showed *that* tiling causes the missing blur, not *how*. The tiled runs
on 4 scenes show that the blur follows a rule (Figure 29). If a tile also holds something nearly
in focus, planes get 105% of the wanted blur. If nothing in it is sharp, they get only 22%. The probe maps
of Phase 2 show the same pattern. So one curve cannot correct the tiled mode: at best it would lower the
mean error from 4.5 to about 3.4 px. A curve that also knows the lowest D in the tile could reach about
2.1 px. Both numbers are predictions on held-out scenes, not results.

![Blur by tile content](figures/tiled_rule.png)

**Figure 29.** Left: tiled blur, by what else is in the tile. Right: the error each correction would leave at best.

**Can the map make up for it?** Only partly. With nothing sharp in the tile, D = 15 and up gives a predictable blur of
20 px or more, but smaller blurs are unreliable (Section 5.1.1). Of the 25 planes in such tiles, 20 want less than
20 px. So the 2.1 px above is probably too optimistic.

**Still missing:** Correction A has been run with tiles on one scene only, and the version that knows the tiles is not
built.

#### 5.2.2 Untiled: close on simple scenes, too much blur on varied ones

**On the first scene, removing the tiles helped more than correcting the map.** Without any correction, the mean error
fell from 9.2 to 3.0 px. Correction A, still built from the tiled curve here, made it 4.3 px (Figure 30).

![Untiled result](figures/phase3_once/patches_untiled.png)

**Figure 30.** The same request without tiles. Planes 2, 3 and 4 are now close to what we want. Plane 0
gets too much blur, because A was built for a model that blurs too little.

- **Untiled BokehNet has its own error.** It draws 0.75 × 2D at D = 5.4 but 1.13 × 2D at D = 18: too little
  at small D, too much at large D. Across the five planes r rises steadily with D, so a new curve should
  be able to correct it. That is what the untiled curve of Section 5.1.2 does.
- **Some dead zone remains.** Plane 1 (D = 2.6) stays sharp in all four runs.

**On 4 scenes, Correction A lowers the mean error from 1.49 to 1.22 px.** It now uses the untiled curve. The
median stays at 0.99 px, and the bias goes from +0.73 to −0.16 px. It helps where the blur is large:

| Wanted blur | Planes | Median error, none → A | Bias, none → A |
| --- | --- | --- | --- |
| 2–13 px | 42 | 0.77 → 0.77 px | −0.26 → −0.21 px |
| 13–30 px | 28 | 1.04 → 0.79 px | +0.63 → −0.51 px |
| 30–56 px | 12 | 3.29 → 2.29 px | +3.82 → −0.78 px |

**Did A succeed?** We had asked for a smaller median error and a bias closer to zero. The bias passes. The
median error is 0.9899 px with A and 0.9901 px without, which we count as a tie. A is better on 55 of
the 96 planes. So A removes the systematic excess at large blurs, and small blurs had little left to correct.

**On the training scenes, untiled blurs too much.** The 240 runs collected for Correction B, all without
correction, cover 120 more varied scenes. We took the patches that pass our validity rule, and one value per run
(Figure 31):

| Wanted blur | r / r\*, calibration scenes | r / r\*, training scenes | Typical error, training scenes |
| --- | --- | --- | --- |
| 2–13 px | 1.00 | 1.27 | 1.8 px |
| 13–30 px | 1.03 | 1.17 | 3.7 px |
| 30–56 px | 1.08 | 1.23 | 9.2 px |

![Untiled BokehNet on the training scenes](figures/untiled_training_scenes.png)

**Figure 31.** Untiled, no correction. Most training scenes lie above the dotted line, and above the curve that we
measured on flat cards.

A curve refitted on these scenes would lower the typical error at 30–56 px from 9.2 to about 4.7 px, on scenes it
was not fitted on. The rest differs from scene to scene, so no single curve can remove it. This is what
B could learn. These are predictions, not new runs. We do not know yet why these scenes get more blur. In a
simulation with known blurs, the ruler was off by only about 1 px on such patches, so it is
probably not the cause.

**Point lights** still fail. Only 11 of 38 could be measured without correction and 9 with A, and those were
typically 18 and 12.5 px off.

#### 5.2.3 Side by side

**The first scene, all four runs** (Figure 32):

![Errors of the four runs](figures/paper/closed_loop_errors.png)

**Figure 32.** Error per plane for all four runs.

| Error over 5 planes | Tiled, none | Tiled, A | Untiled, none | Untiled, A (tiled curve) |
| --- | --- | --- | --- | --- |
| mean size | 9.2 px | 7.2 px | **3.0 px** | 4.3 px |
| median size | 7.7 px | 6.8 px | 2.7 px | **2.2 px** |
| bias (with sign) | −9.2 px | −6.6 px | −1.1 px | +3.1 px |

> **Why we changed: from tiled to untiled** (*later changed again, see the next box*)**.** We first kept tiling because it is the Genfocus default, and
> so what users get. But a correction needs blur to be a function of D, and with tiles it also depends on
> what else falls in the tile. Untiled runs are also about twice as fast. The price is that we no longer
> test the default mode, and that the curve must be measured again. Genfocus warns of artefacts without
> tiles at this size. We have seen none so far. Tiled runs remain as a reference.

**The 4 scenes with 6 lens settings** (Figure 33):

![Full closed loop](figures/phase3_closed_loop.png)

**Figure 33.** Wanted against measured blur, one mark per plane and lens setting. On the dashed line, the blur
is exactly right.

| | Median error | Mean error | Bias |
| --- | --- | --- | --- |
| tiled, no correction (Genfocus default) | 2.61 px | 4.48 px | −3.24 px |
| tiled, Correction A | *not run* | *not run* | *not run* |
| untiled, no correction | 0.99 px | 1.49 px | +0.73 px |
| untiled, Correction A | 0.99 px | 1.22 px | −0.16 px |

**Removing the tiles did most of the work.** With tiles, 21 of the 68 planes that want more than 5 px stayed
sharp. Without tiles, one did.

**Front and behind.** With tiles, planes behind the focus lost much more blur than planes in front: 11.6 against
3.6 px on average, for wanted blurs of 13–26 px. Without tiles we see no clear difference at similar blur sizes.

> **Why we changed: correct both modes.** After the calibration scenes we called untiled "correct" and planned to
> correct only the tiled mode. The training scenes showed that untiled has its own error. Tiled is the Genfocus
> default, and untiled is the more accurate mode so far. Each now gets its own curve, Correction A and Correction B.

*Sources: [phase3_closed_loop_once.md](experiments/phase3_closed_loop_once.md), [phase3.md](checkpoints/phase3.md),
Step 4, and [tiled_correction_analysis.md](experiments/tiled_correction_analysis.md).*

### 5.3 Stage 3: Correction B

#### 5.3.1 Both modes: the overfit test blocks training

**The first overfit test failed, although its number looked perfect.** The classic first test is to
memorise a tiny dataset. On 4 runs with λ = 0, the error of D fell from 8.76 to 0.19 Genfocus units
(Figure 34). But the loss counted only the 2 × 2 map pixels at the centre of each patch. The network
corrected exactly those and left the rest as A had it (Figure 35). Just outside the centres the error was
still 8.91. λ = 0.1 did not prevent this.

![Overfit test](figures/phase4_overfit.png)

**Figure 34.** The first overfit test, measured at the patch centres only. The test used the old tiled curve
on untiled data, so the dashed line says nothing about how good A is.

![Dots in the predicted map](figures/phase4_overfit_dots.png)

**Figure 35.** Why the test failed. The light dots are the corrected patch centres. Bottom row: a close-up.

> **Why we changed: the loss covers whole areas.** Each patch now counts with its middle 8 × 8 map pixels.
> Neighbouring patches touch, so the network cannot get away with dots. The
> dots are no longer rewarded, but the test **still does not pass**: in 300 steps the error fell only from
> 8.8 to 6.9. The cause is not known yet, and real training waits for it.

Tiled and untiled B share this code, so neither can be trained before the test passes.

#### 5.3.2 Tiled: no data yet

A tiled B needs its own training runs (about 11 GPU-hours) and an input that shows where the tiles are. We decide on it
after the version of Correction A that knows the tiles, because B has to beat that one.

#### 5.3.3 Untiled: data collected, not trained

**The data.** All 240 runs with D up to 33 are collected, on 120 scenes. B trains on these. The 120 runs for
D = 33 to 100 are kept for the optional large-D stage.
Section 5.2.2 shows what B could learn from them: an error that differs from scene to scene.

**The first training pair** is shown in Figure 36. Of its 961 patches, 338 are valid. Before the disc rule
it was 573, including a ring of patches around the dark cube that read about 30 px too much. That
was probably the ruler mixing two depths, not BokehNet.

![First collected scene](figures/paper/one_scene.png)

**Figure 36.** One collected example (untiled). The last panel shows r − g(D): what A would get wrong.

> **For you to interpret.** Is the last panel structured, with whole objects in one colour, or random
> speckle? Structure would mean that B has something to learn. Keep in mind that g is still the *tiled*
> curve here. Untiled BokehNet blurs more at large D, so some overall red is expected. Compare objects
> with a similar D.

**Pending: Correction B on validation scenes.** The tiled table follows once its plan is fixed.

| | No correction | A | B |
| --- | --- | --- | --- |
| error of D, requests of 0–8 | – | *pending* | *pending* |
| error of D, 8–33 | – | *pending* | *pending* |
| median blur error in a closed loop (px), our lenses | *pending* | *pending* | *pending* |

Ranges above D = 33, and stronger virtual lenses, are left to the optional large-D stage.

### 5.4 Stage 4: final evaluation (pending)

Planned: 8 locked test scenes × 4 lens settings × 3 methods × 2 seeds, for one mode. The lenses are the
realistic ones (blur up to 56 px, D ≤ ≈33), so the results hold for that range. An optional last stage
re-renders the same scenes with stronger lenses (100–250 px).
Testing both modes doubles the runs, which is still to be decided. The
project's targets are:

- a blur error at least 30% lower than without correction,
- image similarity to Blender's render that does not get worse, and
- B better than A.

| | Blur error | Change | LPIPS | SSIM | PSNR |
| --- | --- | --- | --- | --- | --- |
| tiled, no correction | *pending* | – | *pending* | *pending* | *pending* |
| tiled, Correction A | *pending* | *pending* | *pending* | *pending* | *pending* |
| tiled, Correction B | *pending* | *pending* | *pending* | *pending* | *pending* |
| untiled, no correction | *pending* | – | *pending* | *pending* | *pending* |
| untiled, Correction A | *pending* | *pending* | *pending* | *pending* | *pending* |
| untiled, Correction B | *pending* | *pending* | *pending* | *pending* | *pending* |

LPIPS, SSIM and PSNR are standard scores of how similar two images are.

## 6. Discussion

![The path so far](figures/paper/timeline.png)

**Figure 37.** The project so far, with the three results that changed the plan.

**Obedience is more than a gain error.** We hoped for a smooth curve that only needed inverting. We did
find one, but several effects do not fit it:

| Problem | Can A fix it? | Could B fix it? |
| --- | --- | --- |
| Wrong size, same for all content | yes | yes |
| Offsets between textures | no | perhaps: it sees the image |
| Dead zone (mostly gone without tiles) | no | perhaps: it sees the whole map |
| Point lights | no | no: no map we tried makes a disc |
| Tiling | only a small part, unless it knows the tile | perhaps, if it knows the tiles |
| Too much blur without tiles | partly | perhaps: what remains differs between scenes |

**A controlled test can miss how a model behaves in use.** Our curve looked reliable on probe maps, and
then failed on the first realistic scene. Running that one example before the large batch saved us from
testing a correction on 24 cases where it could not work.

### Limitations

- **The closed loop used one seed and simple scenes** of flat, textured planes. On the training scenes untiled
  BokehNet does clearly worse, and no correction has been run there yet. The tiled mode was not tested on them.
- **A was tested on the scenes we used to develop it.** The curve comes from separate texture cards, but
  only the locked test scenes give an independent number.
- **All data is synthetic.** BokehNet may behave differently on real photos.
- **The top of both curves is uncertain.** With tiles, only 12 boxes passed at D = 100, and the textures
  differ by 17.5 px. Without tiles, none passed.
- **Neither correction has been tested at large blur**, and our final test scenes need at most 56 px.
  The corrections are built and tested only up to 56 px. Above that, only the optional large-D stage will tell.
- **Training patches at large D come mostly from walls and big surfaces.** B may learn little there about
  small objects.
- **The ruler finds the best-fitting uniform disc.** If BokehNet's blur has another shape, r is an
  effective size.

### Open questions

1. Why do the training scenes get more blur than the untiled curve predicts?
2. How does Correction A do above 56 px?
3. Can the map give blurs below 20 px in a tile with nothing sharp? One idea is to add a small sharp spot to the tile.
4. Does looking at the image help, or is a good curve enough?

### Next steps

1. Find out why B fails its overfit test, and fix it. This blocks B in both modes.
2. **Untiled:** refit A on the training scenes (cameras 0–1) and test it in a closed loop. Then train B on the
   240 runs. The 120 runs for D = 33 to 100 wait for the optional large-D stage.
3. **Tiled:** test whether a small sharp spot in the map makes the rest of the tile blur correctly. Then choose how
   Correction A should handle the tiles, and only after that decide on B.
4. Write down the final evaluation protocol, and only then unlock the test scenes.

## References

1. Tuan Mu, C.-W., Huang, J.-B., Liu, Y.-L. *Generative Refocusing: Flexible Defocus Control from a Single Image.* ICLR 2027, arXiv:2512.16923.
2. *AnyBokeh: Physics-Guided Any-to-Any Bokeh Editing with Optical Fingerprint Transfer.* arXiv:2606.31959, 2026.
3. Potmesil, M., Chakravarty, I. *A Lens and Aperture Camera Model for Synthetic Image Generation.* SIGGRAPH 1981.
4. Peng, J. et al. *BokehMe: When Neural Rendering Meets Classical Rendering.* CVPR 2022.
5. Black Forest Labs. *FLUX.1-dev.* 2024.
6. Lipman, Y. et al. *Flow Matching for Generative Modeling.* ICLR 2023.
7. Hu, E. et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
8. Tan, Z. et al. *OminiControl: Minimal and Universal Control for Diffusion Transformer.* ICCV 2025.

## Appendix A: decision log

All dates are in December 2026.

| Date | Question | Decision | Why |
| --- | --- | --- | --- |
| 13 | Continue after the setup phase? | go | our wrapper reproduces Genfocus exactly, and all simple tests pass |
| 13 | Tiled or untiled? | tiled (*reversed on the 20th*) | the Genfocus default |
| 13 | Which lens formula? | Blender's, K = f²/N | Blender is the ground truth |
| 17 | Grid size and margin | 3 × 3 cells, 120 px margin | blur from neighbours reaches about 100 px |
| 17 | Point lights in the curve? | no, reported as a finding | BokehNet makes no discs to measure |
| 17 | Range of the grid maps | D ≤ 40; constant maps above | a 101 px box cannot measure larger blurs |
| 17 | Boxes blurred flat | marked unmeasurable, left out | the ruler's number means nothing there |
| 17 | Which readings count? | confidence ≥ 0.7, no texture limit | fixed before the fit; the curve hardly depends on it |
| 17 | One curve, or one per texture? | one | a curve cannot know the texture |
| 17 | Grid and constant maps | pooled | simplest; the 8% step is reported |
| 17 | Meaning of D | radius, so D = r\*/2 without correction | BokehMe's definition, and the data agree |
| 20 | Flat steps in the curve | use the middle D | leans to neither side |
| 20 | Unreachable blurs | D = 100 above the curve, 0 below 2.2 px | the closest the model can get |
| 20 | Dead zone | curve c (blurred regions only) | right size whenever a region blurs |
| 20 | Curve type | isotonic | equal accuracy, better at large blurs |
| 20 | Tiled or untiled, again | **untiled** for the curve, A, B and the final test | with tiles, blur is not a function of D alone |
| 20 | Tiled or untiled, a third time | correct only the tiled mode (*reversed the same day*) | untiled was right to about 1 px on the calibration scenes |
| 20 | Tiled or untiled, a fourth time | **both**, each with its own curve, A and B | untiled blurs 17–27% too much on the training scenes |
| 20 | Assets of validation scenes | separate from training | the test scenes are also all new |
| 20 | Largest D in training | 33 (*reversed the same day*) | covers the largest blur in our scenes (56 px) |
| 20 | Largest D in training, again | 100, with one more camera per scene (*reversed on the 22nd*) | nobody has tested A above 33 |
| 22 | Largest D for A, B and the final test, a third time | **33** (blur ≤ 56 px); D 33–100 is an optional extra stage | our lenses and test scenes never go higher, and large-D readings are unreliable |
| 20 | Patches near depth edges | left out (the disc rule) | a wide blur there mixes two depths |
| 20 | Loss at large D | relative error above D = 8 | otherwise large D would rule the training |
| 20 | Variation of D inside a patch | at most 5%, or 0.25 | one patch should have one request |
| 20 | Front or behind focus | saved, but not given to the network for now | the full closed loop will show if it matters |
| 20 | Train B from scratch too? | no, only on top of A | little data; the price is not knowing how much A helped |
| 20 | Network size | 1–2M parameters | a larger one would memorise about 100 scenes |
