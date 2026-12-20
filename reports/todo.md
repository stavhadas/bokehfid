# Todo: until the next work meeting

*Updated 2026-12-20. Details: [phase3.md](checkpoints/phase3.md), [phase4.md](checkpoints/phase4.md).*

**How to submit a job.** Use a new job name each time. `<PULL>` is either `git pull &&` or nothing, as each
step says:

```bash
runai-bgu submit python -n <job-name> -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && <PULL> source jobs/env.sh && <command>"
```

> **No `git pull` on the cluster until collect-a, collect-b and any Phase 3 job have finished.** Their result
> files would record the wrong commit. If collect-a or collect-b dies, restart it with its original command
> but **without** `git pull`. It continues where it stopped.

## 1. Waiting for

- [ ] **collect-a and collect-b** (240 runs). Done when `ls data/collect/*.json | wc -l` gives 240. Progress:
      `tail runs/phase4/collect.log`
- [ ] **Phase 3 untiled** (40 sweep runs, the new curve, 74 closed-loop runs; about 2–3 GPU-hours). Done when
      `runs/phase3/phase3_closed_loop.png` exists.
      **Not submitted yet? It can go now, without `git pull`:** `bash jobs/phase3_untiled.sh`
- [ ] **Overfit test with the new loss** (running on the laptop). Claude reports it.

## 2. Send these when section 1 is done

In this order. Only the first one pulls.

- [ ] **Measure the 240 runs again** (under an hour, BokehNet doesn't run). With `git pull &&`:
      `bash jobs/collect_phase4.sh --remeasure`
      Done when `data/collect_wide/` has 240 `.json` files.
- [ ] **collect-c, one scene** (a few minutes): `bash jobs/collect_phase4.sh --cameras 2 --count 1`
- [ ] **Look at it before sending the rest:** `python scripts/reports/phase4_one_scene_figure.py train_0000_2`
      (writes `runs/phase4/one_scene/train_0000_2.png`). Is the output really blurred? Are there valid patches at
      large D? If this camera gave none, try `--first 1 --count 1`.
- [ ] **collect-c, all scenes** (about 2 GPU-hours): `bash jobs/collect_phase4.sh --cameras 2`
      Done when `data/collect_wide/` has 360 `.json` files.
- [ ] **Overfit test on the GPU** (minutes; any time after the re-measuring):
      `python scripts/train_correction.py --overfit-n 4 --epochs 300 --lam-tv 0 --curve reports/response/response_texture_c.json`
      Passes if `mae_B` gets close to 0.

## 3. Check before training

- [ ] The overfit test passed. **If not, don't train:** tell Claude.
- [ ] Look at the untiled curve. Does it rise cleanly, and how far up does it reach?
- [ ] Does it stay below 2.9 px per unit of D? The disc rule assumes this. If not, tell Claude: the
      rule needs a new number, but no new runs.

## 4. Send after the checks (needs the untiled curve and all 360 runs)

- [ ] `python scripts/train_correction.py --lam-tv 0`
- [ ] `python scripts/train_correction.py --lam-tv 0.01`
- [ ] `python scripts/train_correction.py --lam-tv 0.1`

## 5. Copy to the laptop when ready

From `~/bokehfid` on the cluster, into the same folders here. Claude then updates the paper and checkpoints.

- [ ] Phase 3: `runs/phase3/samples_untiled.csv`, `runs/phase3/response/`, `runs/phase3/closed_loop.csv`,
      `runs/phase3/phase3_closed_loop.png`
- [ ] Phase 4: `runs/phase4/collect.log`, `runs/phase4/one_scene/`, `runs/phase4/train/`

## 6. For you, no GPU needed

- [ ] Read [paper.md](paper.md), and fill in the author names.
- [ ] Interpret the first training pair (Figure 31): structure, or speckle? Write it in `phase4.md`, Step 3.

## 7. For the meeting

- [ ] Does Correction A pass its success rule? (Phase 3 closed loop)
- [ ] Choose λ, and compare B with A in each range of D.
- [ ] Choose the two stronger virtual lenses for Step 7. Claude proposes them first.
- [ ] Should the final test also include a stronger lens? Without one it never goes above D ≈ 25. Decide
      before the test scenes are unlocked.

## 8. For Claude

- [ ] Report the overfit result, and add it to the paper and `phase4.md`.
- [ ] Propose the two stronger lenses.
- [ ] Write Step 7: `correct_B` and `scripts/closed_loop_val.py`.
- [ ] Add an option to train on 25% and 50% of the scenes, to see whether more data would help.
- [ ] Fill in the paper's pending tables, and run Checkpoint 3 when the Phase 3 results are here.
