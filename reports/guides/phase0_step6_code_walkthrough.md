# Phase 0, Step 6: how a defocus map reaches BokehNet

A guided reading. It takes you to the right lines and explains the unfamiliar parts. The answers
are yours to write: each stop ends with questions, and there is a template at the bottom.

Line numbers are for Genfocus commit `54752a1` (the submodule) and BokehMe commit `8b3ed55`.
Links open best from VS Code.

**Before you start:** don't open the "Check your answers" toggle on the tutorial page until you
have written all seven.

## The path of the data

```
photo ────────────────────────────────────────► Condition ─┐
                                              (lines 161)  │
depth ─► disparity ─► focus ─► map ───────────► Condition ─┼─► generate() ─► tiles ─► image
         (89-108)    (112-132)  (137-140)       (line 162) │    (167-179)    (flux.py 562-776)
                                                           │
                                  inside generate(): each Condition goes through the VAE
                                  and becomes tokens (flux.py 38-65, 99-143)
```

Unless a file is named, line numbers refer to
[Inference_bokehNet.py](../../third_party/Genfocus/Inference_bokehNet.py). Skim its `main()` once
from top to bottom (lines 49-183), then start.

---

## Stop 1: depth to disparity

**Read:** [lines 89-108](../../third_party/Genfocus/Inference_bokehNet.py#L89-L108).
There are two branches: a depth file you pass with `-d`, or Depth Pro. Compare how they end.

**The Python**

- `cv2.resize(depth_arr, (w, h), ...)`: OpenCV takes size as (width, height), while array shapes
  are (height, width).
- `np.where(condition, a, b)`: element by element, take `a` where the condition is true, else `b`.
- `np.finfo(np.float32).max`: the largest finite float32, about 3.4e38.

**Try it** (NumPy only, no GPU):

```python
import numpy as np

depth = np.array([0.5, 2.0, 0.0, -1.0], dtype=np.float32)
safe = np.where(depth > 0.0, depth, np.finfo(np.float32).max)
print(1.0 / safe)
```

**Why it matters:** the golden test (Step 7) and your Blender depth both enter the pipeline here.
If the units or the handling of bad pixels differ, the map differs.

**Answer**

1. Which operation turns depth into disparity?
2. After line 94, is there any rescaling by the image's own minimum or maximum? Look as far as
   line 140 before you decide.
3. What disparity does an invalid pixel get, and what would that mean physically: near or far?

## Stop 2: choosing the focus

**Read:** [lines 112-132](../../third_party/Genfocus/Inference_bokehNet.py#L112-L132).

**The Python**

- `disp[mask_np > 0]`: boolean indexing. It returns a flat list of the values where the mask is on.
- `disp[ty, tx]`: row first, then column, so `y` comes before `x`.
- Lines 125-126 convert your point from the original image size to the resized one, then keep it
  inside the image.

**Why it matters:** focus is where the requested blur is zero. In Phase 1 you compare against a
thin lens focused at a known distance.

**Answer**

1. There are three cases. Which `if` branch wins when you pass both `--mask` and `--point`?
2. For each case, which statistic or pixel becomes `disp_focus`?
3. What happens with an empty mask?

## Stop 3: the map itself

This is the most important stop. Step 7 turns it into our own function, and every later
measurement depends on it.

**Read:** [line 20](../../third_party/Genfocus/Inference_bokehNet.py#L20), then
[lines 137-140](../../third_party/Genfocus/Inference_bokehNet.py#L137-L140).

**The Python**

- `np.abs`: absolute value.
- `torch.from_numpy(x)`: the same numbers as a PyTorch tensor.
- `.unsqueeze(0)`: add a new axis of size 1 at position 0.
- `.clamp(lo, hi)`: values below `lo` become `lo`, values above `hi` become `hi`. No error is raised.
- `.repeat(n, 1, 1)`: copy the data `n` times along the first axis.

**Try it** (NumPy's versions of the same operations):

```python
import numpy as np

x = np.zeros((4, 6))           # H=4, W=6
a = x[None]                    # like unsqueeze(0)
b = np.tile(a, (3, 1, 1))      # like repeat(3, 1, 1)
c = b[None]                    # unsqueeze(0) again
print(a.shape, b.shape, c.shape)
print(np.clip([-0.5, 0.2, 1.7], 0, 1))
```

**Why it matters:** a mistake here still produces a blurry, plausible image. Only the golden test
catches it.

**Answer**

1. On paper, write one formula from `depth` to `cond_map`, using your results from stops 1 and 2.
2. Which of `k_value` and `MAX_COC` is chosen by the user, and which is fixed?
3. Follow a pixel whose value before the division is 150. What reaches the model? Is the user told?
4. Why is the absolute value there? What information about the scene is lost because of it?

## Stop 4: shape, range and preprocessing

**Read:** [lines 161-162](../../third_party/Genfocus/Inference_bokehNet.py#L161-L162), then in
[flux.py](../../third_party/Genfocus/Genfocus/pipeline/flux.py):
[`Condition`, lines 99-143](../../third_party/Genfocus/Genfocus/pipeline/flux.py#L99-L143) and
[`encode_images`, lines 38-65](../../third_party/Genfocus/Genfocus/pipeline/flux.py#L38-L65).

**The ideas**

- A **Condition** is an input the model looks at but does not denoise. Here there are two.
- The **VAE** compresses an image into a much smaller grid of numbers (the latent). FLUX then
  packs that grid into a sequence of **tokens**. One token covers 16×16 pixels.
- `image_processor.preprocess` (line 43) is diffusers' standard photo preparation. It converts a
  PIL image to a tensor and rescales its values. Find out from what range to what range: print
  `pipe.image_processor.config` on the cluster, or look up `VaeImageProcessor.normalize`.

**Answer**

1. Which of the two conditions skips line 43, and which argument controls that?
2. So in what range does the map enter the VAE, and in what range does the photo?
3. From stop 3: what are the four numbers in the map tensor's shape?
4. The call on line 162 passes `[0, 0]` and `1.0` positionally. Which parameters of
   `Condition.__init__` are they, and what do these values change (lines 130-137)?
5. Look at line 45: `latent_dist.sample()`. What does the word "sample" tell you about encoding the
   same map twice? Keep this in mind for stop 5.

## Stop 5: the generation call

**Read:** [lines 164-179](../../third_party/Genfocus/Inference_bokehNet.py#L164-L179) and
[`seed_everything`, flux.py lines 27-30](../../third_party/Genfocus/Genfocus/pipeline/flux.py#L27-L30).

**The ideas**

- There are **two** sources of randomness: PyTorch's global state, and a separate
  `torch.Generator` object passed into `generate`.
- **Guidance scale** says how strongly to push toward the text prompt. FLUX.1-dev takes it as an
  input number.
- `torch.no_grad()`: we only run the model, we don't train it, so no gradients are stored.

**Why it matters:** your `run_bokeh()` must reproduce all of this, and Phase 2 measures how results
vary with the seed.

**Answer**

1. Write down the prompt, the guidance scale, the default number of steps and both seeds.
2. Can a user change either seed from the command line?
3. Which random draw does each seed control? Hint: compare line 45 of `flux.py` (stop 4) with where
   `generator` is used to create the starting noise (flux.py, around lines 535-546).

## Stop 6: tiling

**Read:** [lines 156-158](../../third_party/Genfocus/Inference_bokehNet.py#L156-L158), then in
`flux.py`: the default on
[line 486](../../third_party/Genfocus/Genfocus/pipeline/flux.py#L486), the decision and tile
positions on
[lines 562-602](../../third_party/Genfocus/Genfocus/pipeline/flux.py#L562-L602), and the loop on
[lines 718-775](../../third_party/Genfocus/Genfocus/pipeline/flux.py#L718-L775).

**The idea:** at each denoising step, the transformer can process the image in overlapping square
tiles instead of all at once. The tiles' predictions are averaged with Gaussian weights, so each
tile counts most at its center.

**The unit trap:** `TILE_SIZE`, `latent_h` and `overlap` are counted in **tokens**, not pixels
(one token is 16×16 pixels).

**Try it:** reproduce the tile positions for a 1024×1024 image.

```python
import numpy as np

TILE_SIZE = 32                 # flux.py line 486
latent = 1024 // 16            # tokens per side
stride = TILE_SIZE - TILE_SIZE // 8
pos = np.arange(0, max(1, latent - TILE_SIZE + 1), stride)
if pos[-1] + TILE_SIZE < latent:
    pos = np.append(pos, latent - TILE_SIZE)
print("starts in tokens:", pos, "in pixels:", pos * 16)
```

**Answer**

1. There are two places that can switch tiling off. What does each test?
2. How big is a tile in pixels, and how wide is the nominal overlap?
3. Do all neighboring tiles overlap by the same amount? Use the printed positions.
4. Is tiling on for our 1024×1024 images by default?
5. A tile sees only its own part of the image. Why might that matter when the requested blur disc
   is large and close to a tile edge?

## Stop 7: radius or diameter?

The open question. Genfocus's code can't answer it, but the simulator that produced its training
data, **BokehMe**, gives a clue.

**Read**

- [demo.py line 120](https://github.com/JuewenPeng/BokehMe/blob/8b3ed556dc146207c9bb39fccd078a113f8d1bd8/demo.py#L120):
  what `K` is called.
- [demo.py line 178](https://github.com/JuewenPeng/BokehMe/blob/8b3ed556dc146207c9bb39fccd078a113f8d1bd8/demo.py#L178)
  and [line 36](https://github.com/JuewenPeng/BokehMe/blob/8b3ed556dc146207c9bb39fccd078a113f8d1bd8/demo.py#L36):
  what number reaches the classical renderer. Follow `defocus_scale` through both lines.
- [scatter.py lines 27-40](https://github.com/JuewenPeng/BokehMe/blob/8b3ed556dc146207c9bb39fccd078a113f8d1bd8/classical_renderer/scatter.py#L27-L40):
  C++ code inside a Python string. For every source pixel, it spreads that pixel's color over a
  disc of neighbors.

**The C++:** `fabsf` is absolute value, `sqrtf` is square root, `atomicAdd` is a `+=` that is safe
when many GPU threads write to the same place.

**Answer**

1. What variable name does the renderer give to `|defocus|`?
2. On line 39, what is compared with what? Draw the set of pixels that pass the test for a value
   of 10. How wide is it?
3. Do the two uses of `defocus_scale` change the number the renderer receives?
4. Write your hypothesis: are Genfocus units a radius or a diameter?
5. How sure are you? Name one way Genfocus's training data could still differ from this demo (for
   example, compare how `disp` is scaled on
   [demo.py line 166](https://github.com/JuewenPeng/BokehMe/blob/8b3ed556dc146207c9bb39fccd078a113f8d1bd8/demo.py#L166)
   with your stop 1). Phase 2 tests the hypothesis.

---

## Done when

All seven answers are written with line numbers, and you can explain the stop 3 formula on a
whiteboard without looking.

## Answer template

Copy into `reports/checkpoints/phase0.md`:

```
CODE READING
1. Depth to disparity (lines ...):
2. Focus (lines ...):
3. Map formula, MAX_COC, a request of 150 (lines ...):
4. Channels, range, preprocessing (lines ...):
5. Prompt, guidance, steps, seeds (lines ...):
6. Tiling, tile size (lines ...):
7. Units (BokehMe lines ...):

HYPOTHESIS
map units are CoC radius / diameter, because ...
```
