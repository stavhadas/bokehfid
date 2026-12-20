# CLAUDE.md

Context for Claude Code working in this repo.

## What this project is

GenAI course final project: measure how faithfully Genfocus's **BokehNet** (FLUX.1-dev + LoRA,
frozen) renders the blur size its defocus map requests, using Blender thin-lens ground truth.
Then correct it with a module in front of the model: **A** = inverse response curve,
**B** = small residual U-Net. See README.md.

## The tutorial is the source of truth for the plan

The plan lives in a Notion tutorial. **Before working on a phase, fetch its page with the Notion
tools** (`notion-fetch` with the page ID) and follow it.

| Page | Notion ID |
| --- | --- |
| Main (overview, conventions, checkpoint protocol, changelog) | `423bacc07c0c813cb382e3c49a670edf` |
| Phase 0 Setup and the bypass | `423bacc07c0c818d99f3d3bdb3e94b06` |
| Phase 1 Blender lab and the ruler | `423bacc07c0c81a382e0ceb646b58451` |
| Phase 2 Response curve | `423bacc07c0c8134afaecdb082b329b8` |
| Phase 3 Correction A | `423bacc07c0c8162b102df513c6e1eb1` |
| Phase 4 Correction B | `423bacc07c0c819aa145f822ecfa8d7a` |
| Phase 5 Final evaluation | `423bacc07c0c81de8446f59708a57778` |
| Phase 6 Report and presentation | `423bacc07c0c81c3abcae5b0dd147885` |

Parent course page (project definition and research proposal): `419bacc07c0c8075ae51df8a4784b59c`.

## Step tags: what you may do

The project is for understanding ML concepts, not for practising coding, so Claude writes all
the code.

- **[Claude OK]**: implement fully from the prompt in the step.
- **[Claude + You]**: implement everything, including the core logic (no gaps), with tests that
  pass. Then explain in a few lines what the core function does and the ML idea behind it. If the
  step holds a judgment call (threshold, validity rule, loss weight, network size), first propose
  it with its trade-off and wait for the students' answer, before they see results it affects.
- **[You]**: reading, running and looking, interpretation, hypotheses, design decisions. Answer
  questions; don't do it for them.

## Checkpoint protocol

When the user says "Checkpoint N":
1. Read `reports/checkpoints/phaseN.md` and the figures it links.
2. Fetch the main page and the pages for phases N+1 to 6.
3. Where the results contradict the pages' assumptions (run counts, GPU-hour estimates,
   thresholds, design choices, function signatures, decision-table branches), update those
   Notion pages with targeted edits, keeping the tutorial's voice (TA to student, explanatory).
4. Append a changelog entry to the main page's "Changelog" section:
   date · checkpoint · what changed in which page · why.
5. Summarize the changes and list any decisions the students must make.

## Conventions (keep consistent across code and the tutorial)

- Images are 1024×1024. Blur values are in **pixels** at that resolution.
- `D` / `defocus_map` = Genfocus units, the value **before** dividing by `MAX_COC = 100`
  (range 0–100; upstream clamps). `r` = measured blur **diameter** in px. `r_star` = desired
  diameter in px (thin lens).
- Upstream map formula (from `Inference_bokehNet.py`):
  `cond = clamp(|K·(1/depth − 1/depth_focus)| / 100, 0, 1)`, 3 channels, passed with
  `No_preprocess=True`. Prompt `"an excellent photo with a large aperture"`, guidance 1.0,
  28 steps.
- Whether Genfocus units are a CoC radius or a diameter is an **open question**, answered in
  Phase 2 and stored as `NAIVE_UNITS` in `maps.py`.
- Measure blur in **linear light** (EXR, or `srgb_to_linear` on PNG).
- Data groups never mix: `data/scenes/calib` (Phases 1–3), `data/scenes/train` (Phase 4, split by
  scene into train/val), `data/scenes/test` (**locked until Phase 5**; never tune on it, and don't
  open it without `UNLOCK_TEST=True`).
- **Tiling (decided 2026-12-20, after Phase 3 Step 4):** untiled BokehNet counts as correct (median
  error about 1 px up to 56 px of blur) and gets no correction. Corrections A and B target the
  **tiled** mode (`tiled=True`, the upstream default at 1024 px), and untiled runs are the reference.
  With tiles, a region's blur depends on D and on the lowest D in its 512 px tile
  (`reports/experiments/tiled_correction_analysis.md`). Never mix tiled and untiled data or curves.
- Seeds default to `{0, 1, 2}`. Every run writes a JSON with all its inputs and the git commit.
- `third_party/Genfocus/` is never edited. Upstream scripts run from that folder (LoRA path `"."`).
- Logic lives in `src/bokehfid/`. Notebooks only display.
- Run one example and look at it before any batch job.

## Compute

1× A100-SXM4-80GB, 128 CPUs (university cluster). The access method (scheduler, paths, internet
on compute nodes) is in the compute card in `reports/checkpoints/phase0.md`. Read it before
writing job scripts.

## Git

Don't commit unless asked. Never commit tokens, `.env`, weights, or anything under `data/` or
`runs/`.
