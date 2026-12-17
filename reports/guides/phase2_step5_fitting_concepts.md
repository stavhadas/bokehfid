# Phase 2, Step 5: the concepts behind fitting the response curve

Read this before Step 5. It explains the two fits (isotonic and parametric) and the ideas around
them: averaging seeds, filtering readings, weights, R² and residuals, the dead-zone options, and
why the curve must be invertible for Phase 3. Each section ends with a short check.

**All figures use toy data**, made up by
[phase2_step5_concepts_figures.py](../../scripts/reports/phase2_step5_concepts_figures.py). That's
on purpose: you approve the confidence and texture-energy thresholds *before* you see a curve
fitted to the real sweep, so that what the curve looks like can't sway the thresholds.

## The pipeline in one picture

```
samples.csv (450 readings: one per box, per seed)
   │
   │  1. keep tiled sweep rows, drop "unmeasured"
   │  2. drop readings with low confidence or low texture energy     ← your thresholds
   │  3. average the 3 seeds of each (run, region) → mean, sd
   │
   ▼
(D, mean r, sd) points ──► isotonic fit   ──► g(D): the curve Correction A inverts (Phase 3)
                      └──► parametric fit ──► a, b, s, R²: the numbers you quote in the report
```

---

## 1. What "fitting a response curve" means

The sweep gives readings: pairs (D, r). A **fit** turns them into a function g with
r ≈ g(D) for *any* D, including the levels we never tried (say D = 33). It does two things at once:

- **It fills the gaps** between the levels we measured.
- **It averages out noise**, so g follows the trend, not each wobble.

Every fit makes an assumption about the *shape* of g. The more you assume, the fewer readings
you need, but if the assumption is wrong, the fit is wrong in a systematic way that more data
won't fix. Our two fits sit at the two ends of that trade-off:

| | Isotonic | Parametric: r = min(a·D + b, s) |
|---|---|---|
| Assumes | only "g never goes down" | a straight line, then a flat ceiling |
| Numbers it produces | a whole curve (one value per distinct D) | three: a, b, s |
| Good at | describing what's there, whatever the shape | summarising and comparing ("gain 0.9") |
| Risk | follows noise; staircase | misses a shape it doesn't have (a smooth bend) |
| Used for | Correction A (Phase 3) | the report and the decision table (Step 6) |

---

## 2. Average over seeds first, then fit

![seed averaging](../figures/phase2_step5_concepts/01_seed_average.png)

Each grid cell was run with seeds 0, 1 and 2. They're the *same* request (same map, same image),
so their spread is BokehNet's own randomness. We collapse them into one point:

- **mean** = the best estimate of what BokehNet draws for this cell;
- **sd** = how much it moves between seeds (the error bar).

Why not throw all three into the fit as separate points? Because they aren't independent: the
fit would count one cell three times and believe it has three times more evidence than it has.

What you must **not** average: different cells at the same D, or different cards. Those differ
for real reasons (the map around the cell, the texture), and that spread is exactly the leftover
error Correction A can't remove. Averaging it away would hide it. (This is the pitfall "averaging
r across levels or scenes" on the tutorial page.)

> **Check.** Two grid cells both ask for D = 16. One gives 27 px, the other 31 px, each with a
> seed sd of 0.5 px. How many points do they add to the fit, and what does the 4 px gap between
> them tell you that the 0.5 px doesn't?

---

## 3. Filtering: which readings can be trusted

Each reading carries two quality numbers from the ruler ([measurement_method.md](../measurement_method.md)):

- **confidence** (0–1): how deep the error minimum is. Near 1, one diameter fits far better than
  the others. Near 0, many diameters fit about equally well, so the reported r is a guess (denim's
  repeating weave is the example from the sweep).
- **texture_energy**: the mean squared gradient of the *sharp* image in the box. A flat, featureless
  box looks the same blurred or not, so the ruler can't see blur there at all.

![filtering trade-off](../figures/phase2_step5_concepts/02_filtering.png)

A threshold is a trade-off between two kinds of error:

- **Too low:** wrong readings get in. One 240 px reading at D = 100 (left panel) can drag the top
  of the curve up by itself.
- **Too high:** you throw away good readings, and not evenly. Confidence falls as blur grows (a
  very blurred box has less structure left to compare), so a strict threshold empties the
  **high-D end first** (right panel, orange). The top of the curve then rests on a handful of
  points, and can be *biased*: you keep only the boxes where blur was easy to measure, which may
  not be typical.

This is why the decision was "try several thresholds and compare": for each pair (confidence,
energy) the analysis script prints how many readings remain **per level** and how a, b, s move.
A good threshold is one where the curve **stops changing** when you make it a bit stricter, while
every level still has enough readings.

> **Check.** At threshold 0.6, D = 100 keeps 15 readings; at 0.8 it keeps 3. The fitted s moves
> from 150 to 165. Which number do you trust more, and why?

---

## 4. Weights

Both fits can take a weight per point: "how much should this point count?". Squared errors are
multiplied by it before summing. Options for us:

- **No weights:** every cell counts the same. Simple, and the default.
- **By the number of readings behind the point:** a constant-map box averages more pixels than a
  grid box. Mild, and easy to defend.
- **1 / sd²** (inverse variance): the textbook choice when sd measures how noisy each point is.
  Here it's risky: with only 3 seeds, an sd can come out near 0 by luck, and that point would get
  a huge weight. And seed sd is *not* the main error anyway: the gap between cards is 10–20 times
  larger (sweep report, 3.4).

In isotonic regression a weight changes the pooled value from a plain mean to a weighted mean
(section 5). In the parametric fit it turns least squares into weighted least squares.

---

## 5. Isotonic regression

### The idea

Find the curve that is as close as possible to the points (least squares), under **one** rule:
it never goes down. Formally, for points sorted by D, choose fitted values ŷ₁ ≤ ŷ₂ ≤ … ≤ ŷₙ that
minimise Σ wᵢ (yᵢ − ŷᵢ)².

Why is "never goes down" the right assumption? Asking for more blur should never give *less*
blur. That is the one thing we're sure of about a blur model. We are **not** sure it's a line (the
sweep already shows a bend above D = 50), so we don't assume one.

### How it's computed: pool adjacent violators (PAVA)

![PAVA step by step](../figures/phase2_step5_concepts/03_pava_steps.png)

1. Walk the points from left to right.
2. When a point is **lower** than the one before it (a "violator", red in panel 0), the rule is
   broken. The best monotone answer for those two is to give both the same value: their (weighted)
   mean. That makes a **block**.
3. After pooling, the new block may now be lower than the block before it. Then pool again
   (panel 2: 9 and 7 became 8, and then 6 still violated, so all three became 7.33).
4. When no violators are left, you're done (panel 3).

It runs in linear time, and the answer is exactly the least-squares optimum under the rule.
scikit-learn's `IsotonicRegression(increasing=True)` does this; points with the same D are
averaged first.

### What you get, and how `predict` reads it

The fit is a **staircase**: flat blocks where the data went down or sideways, rises where it went
up. `IsotonicRegression.predict` then joins the fitted values with straight lines (green in
panel 3), and with `out_of_bounds="clip"` it **stays flat** outside the range of the data.

![isotonic against a line](../figures/phase2_step5_concepts/04_isotonic_vs_line.png)

- **It follows the bend.** The straight line (orange) is too high at both ends and too low in
  the middle, a systematic error. The isotonic curve has no such error, because it assumes no
  shape.
- **It follows the noise too.** Where neighbouring levels wiggle, isotonic keeps the wiggle (if it
  goes up) or flattens it (if it goes down). With 6–35 points per level, that's small, but it's
  why the curve looks a little jagged.
- **Flat outside the data.** Below the smallest D in the fit and above the largest, the curve
  doesn't guess: it repeats the end value. On the left of the figure, D < 8 is flat at the D = 8
  value. That is *not* a claim that BokehNet draws 16 px at D = 2; it's "no data here".

> **Check.** (1) Why is "monotone" the right assumption here, and "linear" not necessarily?
> (This is readiness question 1 on the tutorial page.) (2) In panel 3, the fitted value for
> D = 4, 5 and 6 is 7.33. If BokehNet really gives 9 at D = 4, what went wrong: the method or the
> data?

---

## 6. The parametric fit: r = min(a·D + b, s)

### The three numbers

![the hinge model](../figures/phase2_step5_concepts/05_parametric_hinge.png)

- **a, the gain:** pixels of blur per unit of D. Under the radius convention a perfect model has
  a = 2. a = 1.8 means "draws 90% of what you ask".
- **b, the offset:** the blur at D = 0. For a perfect model, 0. Ours may be a couple of px (the
  sharp floor).
- **s, the saturation:** a ceiling. Above the **kink** at D = (s − b)/a, more D gives no more
  blur. If s comes out above every reading, the data shows no saturation.

Together they give the sentence for the report: "BokehNet draws a·D + b px, up to s px".

### Why `curve_fit` struggles, and what we do instead

`scipy.optimize.curve_fit` moves (a, b, s) downhill along the gradient of the error. The `min`
breaks that: for any point on the line side, the error doesn't depend on s at all, and if the
ceiling sits above every reading, moving it changes nothing. **The gradient is zero, and the
optimiser never moves** (grey area, right panel). Start it in the wrong place and it reports
whatever you gave it.

The fix: **try every kink, and solve the rest exactly.** Fix the kink position D_k. Then the model
can be written as

  r = b + a · min(D, D_k)

which is a **straight line in the new variable** min(D, D_k). So a and b come from ordinary least
squares, with an exact answer, no iterations. Do that for a grid of D_k (say every 0.25 from 4 to
120), keep the one with the smallest error, and set s = a·D_k + b. The right panel is that search:
the error for each D_k, with a clear minimum.

(The tutorial phrases it as "a grid over s, then a line on the points below s". It's the same
model, but splitting by r < s puts noisy readings near the ceiling on the wrong side, and biases
a downward. Splitting by D is exact, so `fit_parametric` will grid over the kink and report s.)

### R²: how much three numbers explain

  R² = 1 − Σ(r − fit)² / Σ(r − mean r)²

R² = 1 means the fit passes through every point; R² = 0 means it's no better than a flat line at
the average r. Because r spans 2 to 150 px, almost any rising curve gets R² above 0.95. So R² alone
says little here. **Look at the residuals.**

![R² and residuals](../figures/phase2_step5_concepts/06_r2_residuals.png)

- **Left:** the data really is a line then a ceiling. Residuals scatter around 0 with no pattern.
- **Right:** the data bends smoothly. R² is just as high (0.993!), but the residuals have
  structure: the hinge model is systematically off where the bend is, and at the top. That
  structure is the part of BokehNet's behaviour three numbers can't describe, and it's the reason
  Correction A uses the isotonic curve, not the hinge.

> **Check.** Your real fit returns a = 1.75, b = 3, s = 190, and every reading is below 160 px.
> What does that say about saturation? How would you write it in the report?

---

## 7. The dead zone: three ways to handle D < 8

The sweep found that below D ≈ 8, a cell is either blurred to about 2D or left sharp, depending on
the rest of the map. A curve r = g(D) assumes **one** r per D; here there are two. The three options
you decided to compare:

![dead zone options](../figures/phase2_step5_concepts/07_dead_zone_options.png)

**(a) Fit only D ≥ 8.** The curve makes no claim below 8 (and `predict` stays flat there).
Honest and simple. The cost: Correction A has nothing to say about small blurs, so in Phase 5 the
small-blur regions are uncorrected by design.

**(b) Fit every D.** The isotonic curve passes *between* the two groups: at D = 4 it gives a value
that's an average of "sharp" and "blurred", which almost no cell actually gets. When the data is a
**mixture** of two behaviours, the mean describes neither. Inverting it in Phase 3 would ask for a
D that gives the "average" blur, which in practice means either too much or none.

**(c) Two parts.** Describe the mixture instead of averaging it:
1. **P(blurred | D):** a classifier. Label each cell blurred or not (for example, r above the sharp
   floor plus a margin), and fit a logistic regression: an S-shaped curve from 0 to 1 (red).
2. **Size when blurred:** a fit on the blurred cells only (green).

The two combine into the expected blur, E[r] = P·size + (1 − P)·floor (dashed). That is close to
what (b) estimates, which shows what (b) really is: an average over a coin flip. (c) keeps the
coin visible. For Phase 3 it says something (b) can't: "at D = 4 you get 2D *with probability
0.3*". And it points to Correction B: something that sees the whole map could predict the coin.
This kind of model is called a *hurdle* model: first clear the hurdle (blur at all?), then how much.

> **Check.** In (c), what would P(blurred | D) look like if the dead zone were pure seed noise
> instead of a map effect? Why does the sweep's finding (the 3 seeds of a cell agree) make the
> logistic curve *not* a description of randomness you could average away?

---

## 8. Pooling grid and constant maps, and one curve for all textures

Two decisions from the sweep report shape what the fit means:

- **Grid and constant maps pooled as they are.** Below D = 40 the points are grid cells, above
  50 constant maps, which give about 8% more blur at the same D. Expect a step between 40 and 50
  that comes from the change of map type, not from D. Isotonic will follow it (it's monotone); the
  hinge will spread it over its slope. Name it in the report.
- **One curve for all four cards.** At test time Correction A doesn't know the texture. So the
  card-to-card spread isn't noise to average away: it's **leftover error**, a floor on how good
  Correction A can be. Report it next to the seed sd, because the comparison of the two (about
  1 px against 10–26 px) is exactly Step 6, question 5.

---

## 9. Why the curve must be monotone: a look ahead to Phase 3

![inversion preview](../figures/phase2_step5_concepts/08_inversion_preview.png)

Correction A works backwards: a user wants blur r*; we find the D with g(D) = r* and send *that*
to BokehNet. Reading a curve backwards only works if each r comes from **one** D, which is why we
insisted on monotone. Two cases Phase 3 will have to decide:

- **Flat steps.** Where isotonic pooled points, g is flat, and r = 28 comes from every D from 16
  to 20. Which one do we pick? (The lowest, the middle, the highest?)
- **Beyond the top.** No D gives more than g(100). A request for r* = 180 px can't be met; we can
  only clip and report it.

That's also why `invert_response` is only a docstring for now: its rules are Phase 3 decisions.

---

## 10. Words used above

| Term | Meaning here |
|---|---|
| Response curve g | the function from requested D to rendered blur r |
| Residual | a reading minus the fit's value at its D |
| Least squares | choose the fit that minimises the sum of squared residuals |
| Monotone (non-decreasing) | never goes down as D grows |
| Isotonic regression | least squares under the monotone rule only |
| PAVA | the pooling algorithm that computes it |
| Parametric fit | a fit with a fixed formula and a few numbers to tune |
| Gain, offset, saturation | a, b, s in r = min(a·D + b, s) |
| R² | the fraction of the spread in r that the fit explains |
| Weights | how much each point counts in the sum of squares |
| Mixture | readings coming from two different behaviours at the same D |
| Logistic regression | a fit of a probability (0–1) as an S-shaped function of D |
| Leftover error | the part of the spread a correction can't remove (cards, map context, seeds) |
| Extrapolation | using the fit outside the D range it was fitted on; isotonic keeps it flat |

## What comes next in Step 5

1. Claude proposes default confidence and texture-energy thresholds, with their trade-off, **before**
   any curve on real data. You approve or change them.
2. Claude writes `response.py` (isotonic + `fit_parametric` by the kink search above) with tests,
   and `analyze_response.py`, which prints the threshold comparison table and fits options a/b/c.
3. You look at `phase2_response.png` and the table, and write the numbers into `phase2.md`.
