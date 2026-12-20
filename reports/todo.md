# Todo: until the next work meeting (Thursday, 24 December)

*Updated 2026-12-20. We now handle **both** modes, tiled and untiled. Each gets its own curve,
Correction A and Correction B. Details: [tiled_correction_analysis.md](experiments/tiled_correction_analysis.md),
[phase3.md](checkpoints/phase3.md), [phase4.md](checkpoints/phase4.md).*

**How to submit a job.** `runai-bgu` commands run on the cluster. Every job needs a new name, so if you send one again,
change the name after `-n`. The general form:

```bash
runai-bgu submit python -n <job-name> -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && <command>"
```

> collect-a and collect-b have finished, so `git pull` on the cluster is safe again.

## 1. Now

- [x] collect-a and collect-b: all 240 runs are complete and on the laptop.
- [x] Decided: handle both modes, each with its own curve, A and B.
- [x] **Unblock `git pull` on the cluster.** Two untracked figures are in the way. Move them aside, then pull:

  ```bash
  cd ~/bokehfid && mkdir -p runs/old_figures && mv reports/figures/phase3_once.png reports/figures/phase3_once_untiled.png runs/old_figures/ && git pull
  ```
- [x] The 8 tiled gap runs: finished and copied.
- [ ] **Measure the 240 runs again** with wider trial blurs (under an hour, BokehNet doesn't run). Can run at the same time:

  ```bash
  runai-bgu submit python -n remeasure -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && bash jobs/collect_phase4.sh --remeasure"
  ```

  Done when this gives 240, on the cluster: `ls ~/bokehfid/data/collect_wide/*.json | wc -l`
- [ ] **Claude: fix B's overfit test.** It failed twice (the error of D fell only from 8.8 to 6.9, and should get close
      to 0). It blocks B in **both** modes. Starts on the laptop, no GPU.

## 2. Untiled

**Correction A**
- [ ] **Decide:** refit the curve on the training scenes? It would lower the typical error at 30–56 px from 9.3 to about
      4.5 px (a prediction). Scenes from the validation split stay out of the fit.
- [ ] **Claude:** propose the success rule, fit the new curve (no GPU), and write the closed-loop script for validation
      scenes. **You:** agree on the rule before seeing results.
- [ ] Run one validation scene and look at it, then the rest: no correction, the old A and the new A.
      *Command: follows with the script.*

**Correction B** (after the overfit test passes)
- [ ] **Decide:** start B with the 240 runs (D up to 33), or first collect the 120 runs at large D (collect-c, about 2
      GPU-hours)? Claude suggests starting with the 240: our lenses need at most D = 28.
- [ ] **Overfit test on the GPU** (minutes). **Don't send it before Claude's fix is pushed,** and the fix may change
      the options:

  ```bash
  runai-bgu submit python -n overfit-b -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && python scripts/train_correction.py --overfit-n 4 --epochs 300 --lam-tv 0"
  ```

  It passes if `mae_B` gets close to 0: `tail -n 3 ~/bokehfid/runs/phase4/train/*/log.csv`
- [ ] **Train, one job per λ. Only if the overfit test passed:**

  ```bash
  runai-bgu submit python -n train-b-tv0 -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && python scripts/train_correction.py --lam-tv 0"
  runai-bgu submit python -n train-b-tv001 -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && python scripts/train_correction.py --lam-tv 0.01"
  runai-bgu submit python -n train-b-tv01 -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && python scripts/train_correction.py --lam-tv 0.1"
  ```
- [ ] Copy the training results, from the repo folder on the laptop:

  ```bash
  scp -r stavhad@bhn20:bokehfid/runs/phase4/train runs/phase4/
  ```
- [ ] Compare B with the new A on the validation scenes. B has to win.

## 3. Tiled

**Gap runs: done.** With nothing sharp in a tile, D = 15 and up gives a reliable blur of 20 px or more. Below that it is
unreliable, and 20 of our 25 planes in such tiles want less than 20 px
([figure](figures/tiled_gap.png), [analysis](experiments/tiled_correction_analysis.md)).

- [ ] **Decide:** test the *anchor* idea (a small sharp spot in the map of each tile) before building the tile-aware A?
      Claude suggests yes: about 4 runs, 12 GPU-minutes.
- [ ] **Claude:** write the anchor test. Send one run, look at it, then the rest. *Command: follows with the script.*
- [ ] **Then choose the tiled Correction A:**
      - a small anchor works → A with anchors
      - it doesn't → the tile-aware A, which helps mainly for blurs of 20 px or more
- [ ] **Claude:** propose its success rule. **You:** agree before seeing any results.
- [ ] Run one scene and look at it, then all 4 calibration scenes (24 runs, about 1.1 GPU-hours).
      *Command: follows with the script.*
- [ ] Compare with no correction (4.5 px mean error) and untiled (1.5 px).

Then decide on a tiled B:

- [ ] Is it worth about 11 GPU-hours of new tiled runs? It has to beat the tiled Correction A.
- [ ] If yes, **Claude** first gives B an input that shows where the tiles are, and adapts the data collection.

## 4. For you, no GPU needed

- [ ] Read [paper.md](paper.md), and fill in the author names.
- [ ] Interpret the first training pair (Figure 36): structure, or speckle? Write it in `phase4.md`, Step 3.

## 5. For the meeting

- [ ] Show the [changelog](changelog.md).
- [ ] Agree on the two decisions (refit A, and which data B starts with) in section 2.
- [ ] **What should the final test compare?** Two modes × three methods doubles the runs. Decide before the test scenes are
      unlocked.
- [ ] Should the final test include a stronger lens? Without one it never goes above D = 28.

## 6. For Claude

- [x] Plot the gap runs.
- [ ] Keep the changelog up to date until Thursday.
- [x] Check "untiled is correct" on the finished collect-a and collect-b runs, once they are copied.
- [ ] Run Checkpoint 3, so that Notion matches the new direction, when you ask for it.
- [x] Update the paper for both modes.
- [ ] Write `correct_B` (Phase 4, Step 7), once the overfit test passes.

## Done

- [x] collect-a and collect-b finished (untiled, D up to 33).
- [x] Phase 3 untiled: finished and copied to the laptop. Typical error about 1 px without a correction.
- [x] Correction A, untiled: the bias passes its success rule, the median error is a tie.
- [x] Untiled curve: rises up to D = 80 (209 px). Nothing reliable at D = 100.
- [x] Analysis of A and B for the tiled mode, from existing runs.

## Later, maybe

- collect-c: 120 untiled runs at D = 33 to 100 (perhaps only to 80, since nothing above was measurable). One scene
  first, look at it, then the rest (about 2 GPU-hours):

  ```bash
  runai-bgu submit python -n collect-c-one -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && bash jobs/collect_phase4.sh --cameras 2 --count 1"
  ```

  Copy and open its output, from the repo folder on the laptop:

  ```bash
  scp "stavhad@bhn20:bokehfid/data/collect_wide/train_0000_2.png" runs/phase4/
  ```

  Only if it looks right:

  ```bash
  runai-bgu submit python -n collect-c -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && bash jobs/collect_phase4.sh --cameras 2"
  ```
- Two stronger virtual lenses, to test the corrections above 56 px of blur.
- Training B on 25% and 50% of the scenes, to see whether more data would help.
