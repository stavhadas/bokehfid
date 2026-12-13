# Does the Model Draw the Blur We Ask For?

**Measuring and correcting the defocus response of a diffusion-based refocusing model.**
GenAI course final project.

[Genfocus](https://github.com/rayray9999/Genfocus) (ICLR 2027) adds lens blur to a sharp photo with
**BokehNet**, a FLUX.1-dev (12B) diffusion model with a LoRA. BokehNet is conditioned on a per-pixel
*defocus map* that says how much blur to draw at each pixel. The paper never checks whether the
*amount* drawn matches the amount requested. This project:

1. **Measures** BokehNet's response curve (requested blur vs rendered blur) against exact ground
   truth from Blender scenes rendered with a thin-lens camera.
2. **Corrects** it without retraining BokehNet, using a module that rewrites the map before it
   reaches the model:
   - **A:** the inverse of the measured response curve (no learning).
   - **B:** a small CNN that also looks at the image content.
3. **Evaluates** both on held-out test scenes.

```
Blender scene ─► depth ─► thin lens ─► desired blur r* ─► [Correction A/B] ─► defocus map D
                                                                                   │
            AIF image ───────────────────────────────────────────────────────► BokehNet (frozen)
                                                                                   │
                                                 measured blur r ◄── measurement ◄─┘  (compare to r* and Blender GT)
```

## The tutorial (start here)

The step-by-step guide lives in Notion:

- **Main page** (overview, architecture, glossary, phase plan, conventions, changelog):
  https://app.notion.com/p/423bacc07c0c813cb382e3c49a670edf

| Phase | Page | Checkpoint file |
| --- | --- | --- |
| 0 Setup and the bypass (go/no-go) | https://app.notion.com/p/423bacc07c0c818d99f3d3bdb3e94b06 | `reports/checkpoints/phase0.md` |
| 1 The Blender lab and the ruler | https://app.notion.com/p/423bacc07c0c81a382e0ceb646b58451 | `reports/checkpoints/phase1.md` |
| 2 Measuring the response curve | https://app.notion.com/p/423bacc07c0c8134afaecdb082b329b8 | `reports/checkpoints/phase2.md` |
| 3 Correction A: inverting the curve | https://app.notion.com/p/423bacc07c0c8162b102df513c6e1eb1 | `reports/checkpoints/phase3.md` |
| 4 Correction B: a small correction network | https://app.notion.com/p/423bacc07c0c819aa145f822ecfa8d7a | `reports/checkpoints/phase4.md` |
| 5 Final evaluation on held-out scenes | https://app.notion.com/p/423bacc07c0c81de8446f59708a57778 | `reports/checkpoints/phase5.md` |
| 6 Report and presentation | https://app.notion.com/p/423bacc07c0c81c3abcae5b0dd147885 | `reports/checkpoints/phase6.md` |

At the end of each phase, fill in the checkpoint file and run the checkpoint prompt from the main
page. Claude then updates the remaining phases to match the actual results.

## Repository layout (built up phase by phase)

```
src/bokehfid/        our package: genfocus_wrapper, optics, measure, maps, response,
                     correction, correction_data, correction_net, metrics, io
blender/             headless Blender scripts (blender -b -P script.py -- args)
scripts/             command-line entry points (sanity, sweep, collect, train, evaluate)
jobs/                cluster job files
notebooks/           view-only notebooks (no logic)
tests/
third_party/Genfocus upstream code as a git submodule, never edited
data/, runs/         rendered scenes and model outputs (git-ignored, reproducible)
reports/             checkpoints, figures, tables
```

## Compute

University GPU: 1× NVIDIA A100-SXM4-80GB, 128 CPU cores. BokehNet peaks at about 45 GB.
Access details are recorded in `reports/checkpoints/phase0.md` (compute card).

## How to reproduce

*Filled in as phases are completed.*
