# How we measure BokehNet's blur (Phase 2 onwards)

This document explains, step by step, how one probe run turns into numbers: what goes into
BokehNet, what comes out, and how the "ruler" reads a blur size off the output. It describes the
code as it is now (`src/bokehfid/probe.py`, `maps.py`, `measure.py`, `scripts/probe_once.py`).
Phase 1 built and validated the ruler against Blender; here we only use it.

## 1. What we are measuring

We hand BokehNet a sharp image and a **defocus map**: a number D per pixel that says how much blur
we want there. D is in **Genfocus units**, 0–100, the value before upstream divides by
`MAX_COC = 100`. We then measure the blur the model actually drew, **r**: the **diameter in
pixels** of the uniform disc blur that best describes the output, at 1024 × 1024.

Plotting r against D over many regions gives the **response curve**. A model that follows its map
perfectly gives a straight line. Its slope tells us the units: r = D if a map unit is a diameter,
r = 2D if it is a radius. Any curve, offset or flattening is the model's error, which Phases 3–4
try to correct.

This is **probe mode**: depth plays no role. We design the maps ourselves, so we know exactly what
was requested in every region.

## 2. One run, end to end

```txt
 aif.png (8-bit sRGB)  ──┐
                         ├─> BokehNet (frozen) ──> output (8-bit sRGB)
 probe map D (H×W)     ──┘                              │
        │                                               │ srgb_to_linear
        │ regions + requested D                         v
        └──────────────────────────────────────>  ruler, per region  ──> (region, D, r, confidence)
                                                   (aif also converted to linear)
```

1. **Input.** The scene's `aif.png`, the all-in-focus image rendered by Blender. We feed the 8-bit
   PNG, because that is what a user of BokehNet would have.
2. **Probe map.** `probe.build_probe` gives the map (float32, H × W) and a list of **regions**,
   each with its requested D and a place to measure: a box (cards) or a centre (point boards).
3. **Model.** `run_bokeh(pipe, aif, map, seed, tiled=True)`, with upstream's settings: prompt "an
   excellent photo with a large aperture", guidance 1.0, 28 steps, tiled denoising. The map is
   divided by 100, clipped to [0, 1], copied to 3 channels and passed as a condition image.
4. **Linear light.** Both the AIF and the output are decoded from sRGB to linear light (section 5).
5. **Ruler.** Each region is measured (section 6 for texture, section 7 for points).
6. **Record.** One CSV row per region, plus the figures (section 9).

## 3. The probe maps

Each run tests many levels at once: different regions get different D.

| Map | Used on | What it is | Measured where |
| --- | --- | --- | --- |
| **Grid** (`grid_level_map`) | texture cards | 3 × 3 cells, one level each, levels 0–40 | the cell's **inner box**: 120 px inside the cell edge, about 101 × 101 px |
| **Voronoi** (`voronoi_level_map`) | point boards | every pixel gets the level of its nearest sphere | a 100 × 100 px window around each sphere |
| **Constant** (`constant_map`) | either (in the sweep: cards, levels 50–100) | one level everywhere | cards: a 3 × 3 grid of about 261 px boxes (40 px margin); boards: every sphere |

**Why a margin.** The model sees the map, but the blur of a region spills over its edge: a
neighbour at D = 100 blurs up to about 100 px into the cell (radius hypothesis). The map also
reaches the model through 16 px latent tokens, so a step in the map is soft over about 20 px.
Hence 120 px. A constant map has no neighbours at other levels, so its boxes only keep a small
distance from the cell and image edges, and can be much larger.

**Why grid maps stop at D = 40.** A 101 px box blurred by much more than 100 px comes out as
flat colour, which can't be measured (Step 3 round 2). Levels 50–100 are therefore measured with
constant maps on 261 px boxes.

**Why points stop at D = 40.** The disc around a sphere has to fit in its 100 px window, and under
the radius hypothesis D draws a disc of about 2D px.

**Which region gets which level.** `probe.probe_levels` takes the scene's seed and a **shuffle**
number (0 or 1). Both shuffles of a scene are drawn in one `assign_levels` call and split, so
together they cover every level evenly, and each holds a random mix of low and high levels. The
random placement means a level is not always next to the same neighbour or in the same part of
the image, so position can't fake a trend.

**Shuffle and seed are separate.** The shuffle decides the map; the run's **seed** only decides
BokehNet's starting noise. The three seeds of one shuffle therefore repeat exactly the same map,
and the spread of r over them is the model's own randomness for that region.

## 4. Why a ruler, and why two

BokehNet's output is an image, not a number. To get r we ask: *what blur would turn the sharp
input into this output?* There are two kinds of content, and each needs its own question:

- **Texture** (cards): every pixel is blurred together with its neighbours. We find the disc
  blur of the sharp patch that best matches the output patch (section 6).
- **Points of light** (boards): an isolated point turns into a visible spot whose size we can
  measure directly (section 7).

Both report a **diameter in pixels**, so their numbers are comparable.

## 5. Linear light

PNG values are sRGB-encoded: brightness is stored on a curve that matches human perception, not
the amount of light. Blur is an average of light, so it must be measured on light values.
`srgb_to_linear` applies the standard decoding:

```txt
linear = v / 12.92                    if v ≤ 0.04045
linear = ((v + 0.055) / 1.055)^2.4     otherwise
```

Without this, a blurred bright point would measure too large and an edge's transition would be
lopsided. Both sides of every comparison (AIF and output) are decoded the same way.

## 6. The texture ruler: `measure_effective_blur`

### The model it fits

For one box, the ruler assumes the output is a blurred copy of the sharp image, up to a small
change of brightness and colour:

```txt
output ≈ a · (AIF ⊛ disc_d) + b        separately for R, G and B
```

- `disc_d` is a **uniform disc** of diameter d, normalised to sum to 1, the shape of a thin-lens
  defocus blur. Its edge pixels are anti-aliased: each kernel value is the fraction of that
  pixel inside the circle, estimated on 8 × 8 points per pixel. So d = 12.5 is a real,
  different kernel from d = 12. Up to d = 1 the kernel is a single pixel (no blur).
- `a` (gain) and `b` (offset) absorb small brightness and colour shifts that are not blur. For
  each channel they are fitted by least squares, and `a` is clipped to [0.5, 2] so a nearly flat
  prediction can't be stretched to fit noise.

### How d is found

1. **Blur the sharp image at many trial diameters.** The trial grid is 0 to 40 px in 0.5 px steps,
   then 42 to 220 px in 2 px steps (220 is past the 200 px disc that D = 100 means under the
   radius hypothesis). The blur is applied to the **whole** AIF, so a box near another texture
   sees its real surroundings. Only past the image border are pixels mirrored.
   (`measure_effective_blur_boxes` does this with FFTs: it transforms the image once and reuses
   that for every diameter and every box.)
2. **Score each trial.** Inside the box, fit `a` and `b` and compute the mean squared error
   against the output. This gives an **error curve**: error against d.
3. **Take the minimum**, refined with a parabola through the best grid point and its two
   neighbours. That diameter is **r** (`d_eff`).

### Confidence and texture energy

- **confidence = 1 − (error at the minimum) / (median error over all trial d).** Near 1: the
  minimum is a deep, narrow dip, and one diameter clearly explains the output best. Near 0: the
  curve is flat, and every d fits about equally well. A flat curve happens when the patch has
  little texture, or when the blur is so large that the output patch is nearly uniform: then any
  big d makes it uniform too.
- **texture_energy** = mean squared gradient of the sharp box. A smooth or flat patch says
  little about blur, whatever the model did.

**When the patch is blurred flat.** If the error keeps falling all the way to the largest trial
diameter, the output patch is flat and the true blur could be anything above it. The ruler's
number is then just the end of the trial range, and its confidence is meaningless (very small
trial blurs fit a flat patch so badly that the minimum looks deep). Such a reading is recorded
with an empty r and status `unmeasured: error minimum at the end of the trial range`, and kept
out of the fits.

The sweep's analysis (Step 5) drops texture rows with low confidence or texture energy. The
thresholds are decided before looking at the fitted curve.

### What "effective" means

If BokehNet's blur is not a uniform disc (for example softer and more Gaussian), the ruler still
returns the disc that best explains it: an **effective** diameter. A deep minimum says the disc is
a good description. The error curve's shape, and the point-board profiles, are where we check
that.

### Worked example (round 1, card_00, cell_12)

Requested D = 8. The error curve dips sharply at d = 16.6 px, with confidence 0.98. So r = 16.6,
and r / 2D = 1.04: a radius-like response. At D = 40 (cell_01) the curve is wide between about
40 and 90 px, with a shallow minimum at 59 (confidence 0.79). That reading is much less certain,
which is why round 2 measures high D on constant maps with 261 px boxes.

## 7. The point ruler: `measure_disc`

A point board is small glowing spheres on a dark background. Blurring a point spreads its light
into a disc, so we measure the disc's size directly, inside a **100 × 100 px window** centred on
the sphere's known position (from the scene's `meta.json`).

1. **Grey.** Average the three channels (linear light).
2. **Background** = median of the window's 2 px border.
3. **Plateau.** Start from the mean of the 10 brightest pixels (above the background). Then twice:
   plateau = median of the pixels brighter than half the current plateau. For a uniform disc this
   settles on the disc's flat level, not on one hot pixel.
4. **Disc** = all pixels above **50%** between background and plateau.
5. **r = 2 · √(area / π)**: the diameter of a circle with the same area. Using the area averages
   out noise along the edge and does not require a perfectly round disc.

Why 50%: when a sharp-edged disc is blurred slightly (by the sphere's own size, by rendering), its
edge becomes a ramp, and the ramp crosses 50% at the original edge.

### When it fails, and what we record

A failed disc is recorded with **r empty** and `status = failed: <reason>`, never as a small
number, because a missing disc is not a small disc.

| Reason | What happened |
| --- | --- |
| the disc touches the edge of the window | the 50% region reaches the window border: the disc is bigger than the window, or the "disc" is background structure |
| the window is smaller than its disc | the border is much brighter than the centre: the window lies inside something larger |
| nothing above the background | nothing in the window is brighter than its border |

### The sphere's own size

Even at D = 0 a sphere has a size: 2.3–3 px on `points_00`. The column **r_aif** is the same
measurement on the sharp AIF, so r at D = 0 can be read against it. For a blurred sphere a good
approximation is r ≈ √(blur² + r_aif²): for small spheres the correction only matters at small D.

### A check we added after round 1: is the light still there?

Blurring moves light around but doesn't destroy it. If BokehNet blurred a sphere into a disc of
diameter 2D, the disc's level above the background would be about

```txt
expected level ≈ (sum of the sphere's light in the AIF window) / (π · D²)     (disc area for diameter 2D)
```

On `points_00` (spheres 2.5 px wide) this expected level was 0.036 at D = 6, but the output's
brightest pixel was 0.0006 above the background: the sphere was **erased**, not blurred. This is
why the round-2 boards use 8 and 16 px balls, which carry about 10× and 41× more light. (A tiny
sphere also falls into the noise by D ≈ 25 even if blurred perfectly.)

## 8. What one run produces: the CSV

`runs/phase2/once/<scene>_<map>_<sh0|L level>_s<seed>/samples.csv`, one row per region:

| Column | Meaning |
| --- | --- |
| `region` | `cell_<row><col>` (cards) or `sphere_<id>` (boards) |
| `x`, `y` | centre of the box or sphere, in pixels |
| `D` | requested level, Genfocus units |
| `r` | measured blur diameter, px; empty if the disc failed |
| `r_aif` | boards: the sphere's own size in the sharp AIF |
| `confidence` | cards: depth of the error-curve minimum (0–1) |
| `texture_energy` | cards: mean squared gradient of the sharp box |
| `status` | `ok`, or `failed: <reason>` |

`run.json` holds every input (scene, map type, level, shuffle, seed, steps, tiled, the level of
every region), the run time, peak GPU memory and the git commit.

## 9. The figures, and how to read them

| Figure | Shows | Read it for |
| --- | --- | --- |
| `sheet.png` | input, depth, map, output, overlay, r against D | the first look |
| `overlay.png` | the output with "D / r" on each region | does r grow with D, region by region? |
| `r_vs_D.png` | measured r against D; dashed r = D, dotted r = 2D; failed discs as crosses at the top | which line the points follow |
| `regions.png` (cards) | each measured box: sharp input, then output | does the blur look like defocus? |
| `error_curves.png` (cards) | error (÷ median, cut at 3) against trial d; blue line = r, dashed = D, dotted = 2D | a deep, narrow dip is a sure reading; a wide, shallow one is not |
| `regions.png` (boards) | each 100 px window, brightness scaled to its own disc; yellow = the 50% contour | is there a disc, and is it round? Failed windows show stretched background noise |
| `profiles.png` (boards) | mean brightness against distance from the centre, one curve per level; dots at r/2 | a uniform disc is flat, then drops sharply at r/2; a blob slopes all the way |

## 10. From runs to the response curve (Steps 4–5)

- The **sweep** (`scripts/sweep_probe.py`) repeats this for every run of the plan: grid maps
  (0–40) on 4 cards × 2 shuffles × 3 seeds, constant maps (50–100) on 4 cards, and the tiling
  check. All rows go into one `runs/phase2/samples.csv`. Point boards are not in the sweep:
  BokehNet does not blur points into discs (Step 3), so they give no curve to fit.
- For each region, average r over its **three seeds**. The mean is the response; the standard
  deviation is the model's randomness. Never average across different regions, levels or scenes
  before fitting.
- Drop failed discs, and texture rows below the agreed confidence and texture-energy thresholds.
- Fit r against D: an **isotonic** (non-decreasing, no assumed shape) curve, which Correction A
  will invert, and a **parametric** r = min(a·D + b, s): gain a, offset b, saturation s.

## 11. How far to trust the numbers

- **Ruler accuracy** (Phase 1, on Blender renders with a known answer): it reads 0.1–0.5 px short,
  and below about 4 px its relative error is larger. That is small next to the effects we see
  (for example 2.7 px at D = 0, or 6.5 px at D = 2).
- **Large blurs on small patches** are uncertain: when the output patch is nearly uniform, many
  large d fit (wide error curves). Larger boxes (constant maps) and several seeds help.
- **The ruler measures the best uniform disc.** If BokehNet draws another shape, r is still a fair
  size as long as the error curve's minimum is deep; the profiles and close-ups are the check.
- **8-bit input and output.** Very faint discs (large blur of a small light) sink below one
  8-bit step and can't be measured, whatever the model does.
