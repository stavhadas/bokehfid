# Todo: until the next work meeting (Thursday, 24 December)

*Updated 2026-12-22. We now handle **both** modes, tiled and untiled. Each gets its own curve,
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
- [x] **Measure the 240 runs again** (done, copied to the laptop; the result above did not change) with wider trial blurs (under an hour, BokehNet doesn't run). Can run at the same time:

  ```bash
  runai-bgu submit python -n remeasure -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && bash jobs/collect_phase4.sh --remeasure"
  ```

  Done when this gives 240, on the cluster: `ls ~/bokehfid/data/collect_wide/*.json | wc -l`
- [x] **Claude: fix B's overfit test.** Fixed and passed (22 December). B now starts equal to A, and the test needs
      1000 epochs at lr 0.003 (error of D 0.055, A 1.93). Details in [phase4.md](checkpoints/phase4.md).

## 2. Untiled

**Correction A** (Phase 3 Step 6; details in [phase3.md](checkpoints/phase3.md), Step 6)
- [x] Decided: refit on the train split. Success rule fixed (the scene-curve A must beat the card-curve A at 13–30 and 30–56 px,
      with its bias closer to 0, and be no more than 0.3 px worse at 2–13 px).
- [x] Claude: fit, validation closed loop and scoring scripts written and tested (no GPU).
- [x] collect-c sent (camera 2, D 33–100, 120 runs, about 2.2 GPU-hours).
- [x] **Decided (22 December): Phases 3–5 stay at D ≤ ≈33 (blur ≤ 56 px).** The refit and B use only cameras 0–1.
      collect-c is for the new optional **Phase 6, Large D**.
- [ ] **When collect-c finishes, move it out of `collect_wide` on the cluster.** It writes into the same folder, and the
      refit, the validation loop and B read every run there. Do this **before** any of those jobs:

  ```bash
  cd ~/bokehfid && mkdir -p data/collect_large && mv data/collect_wide/train_*_2.* data/collect_large/
  ```

  Done when `ls ~/bokehfid/data/collect_wide/*.json | wc -l` gives 240 and `ls ~/bokehfid/data/collect_large/*.json | wc -l`
  gives 120.
- [ ] Copy it to the laptop for Phase 6, into its own folder (from the repo root, in PowerShell):

  ```bash
  scp "stavhad@bhn20:bokehfid/data/collect_large/*" data/collect_large/
  ```
- [x] **Decided 2026-12-22: weighting 1a**, every patch equal, through the median of each bin of D. In the trial
      (5-fold, train split) it was the only option without bias: 1.22 / 2.68 / 4.52 px against the card-curve A 1.38 / 2.37 /
      5.60. The rule stays as fixed.
- [x] ~~Decide: the join above the data~~ and ~~the 56+ px band~~: no longer needed, since Phases 3–5 stay below 56 px.
      The join is revisited in Phase 6 with collect-c.
- [x] Claude: fit the final curve on cameras 0–1 (`--weights patch_median`) and print the prediction for the
      validation runs (in phase3.md). On paper it passes the rule there; the closed loop decides.
- [ ] Commit and push (the job's `git pull` needs the new curve).
- [x] **Validation loop, one scene first** (6 runs, about 7 min), and look at it. Done 2026-12-22: the re-rendered no-correction images are identical to the collected ones; then the full loop (36 val runs) ran and was scored: the scene-curve A passes the rule (`reports/checkpoints/phase3.md`).

  ```bash
  runai-bgu submit python -n refit-val-one -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && bash jobs/phase3_refit.sh --count 1 --check-none"
  ```

  Then the rest (72 runs, about 1.3 GPU-hours):

  ```bash
  runai-bgu submit python -n refit-val -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && bash jobs/phase3_refit.sh"
  ```

  Copy back and score:

  ```bash
  scp -r stavhad@bhn20:bokehfid/runs/phase3/val_loop runs/phase3/
  python scripts/analyze_val_loop.py
  ```

**Correction B** (after the overfit test passes)
- [x] Decided (2026-12-22): B trains on the 240 runs of cameras 0–1 (D up to 33). collect-c is for Phase 6.
- [x] **Overfit test passed** (22 December), with the pass rule agreed beforehand: error of D under 0.5 in each range
      and whole patches corrected, not dots. The command that passed (λ = 0, and the same with `--lam-tv 0.1`):

  ```bash
  runai-bgu submit python -n overfit-b-lr3 -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 && python scripts/train_correction.py --overfit-n 4 --epochs 1000 --lr 3e-3 --lam-tv 0 --name overfit4_e1000_lr3"
  ```

  Figures: `reports/figures/phase4_overfit_passed.png` (curves), `reports/figures/phase4_overfit_maps.png` (maps).
  The real trainings keep the default lr of 1e-3 (decided by the students).
- [x] **Train, one job per λ** (done 22 December; λ = 0 is chosen by the rule, the margin is small):

  ```bash
  runai-bgu submit python -n train-b-tv0 -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && python scripts/train_correction.py --lam-tv 0"
  runai-bgu submit python -n train-b-tv001 -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && python scripts/train_correction.py --lam-tv 0.01"
  runai-bgu submit python -n train-b-tv01 -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && python scripts/train_correction.py --lam-tv 0.1"
  ```
- [x] Copy the training results, from the repo folder on the laptop:

  ```bash
  scp -r stavhad@bhn20:bokehfid/runs/phase4/train runs/phase4/
  ```
- [x] Compare B with the scene-curve A on the validation scenes (offline): B wins, weighted error 0.728 against 0.855, in both
      ranges of D. Figures: `phase4_train_curves.png`, `phase4_val_samples.png`.
- [x] λ = 0 confirmed (22 December).
- [x] **Step 7, untiled: closed loop with B on the 36 validation runs** (done 22 December: **B does not meet the rule**, the refit A is better in every band; see phase4.md). **Decided (22 December): accept this result.** The final test carries the refitted A for untiled; B is reported as a negative result. The rule was fixed beforehand in
      [phase4.md](checkpoints/phase4.md) (B beats the refitted A at 13-30 and 30-56 px, no more than 0.3 px worse at 2-13).
      **One scene first (2 runs), and look at the output images:**

  ```bash
  runai-bgu submit python -n b-loop-one -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 && bash jobs/phase4_closed_loop.sh --count 1"
  ```

  Then the other 34:

  ```bash
  runai-bgu submit python -n b-loop -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 && bash jobs/phase4_closed_loop.sh"
  ```

  Copy back and score (the A runs of Phase 3 must be in `runs/phase3/val_loop` on the laptop):

  ```bash
  scp -r stavhad@bhn20:bokehfid/runs/phase4/val_loop runs/phase4/
  python scripts/analyze_b_loop.py
  ```
- [x] **You, after Phase 5:** write in `phase4.md` (Step 6) whether what B adds is structured or noise. Claude's draft is in `phase4.md`
      (Results table), written 23 December after the untiled final test: noise, for B's purposes. Check it.

## 3. Tiled

**Gap runs: done.** With nothing sharp in a tile, D = 15 and up gives a reliable blur of 20 px or more. Below that it is
unreliable, and 20 of our 25 planes in such tiles want less than 20 px
([figure](figures/tiled_gap.png), [analysis](experiments/tiled_correction_analysis.md)).

**Decided 2026-12-22: build both tiled corrections, and benchmark all of them.** Phase 5, tiled mode, compares five
methods: no correction, Correction A (the tiled card curve, inverted), the tile-aware A, A with anchors, and Correction B.

- [x] **You:** answered Claude's proposals (anchors at the lowest wanted blur; one curve per band of q; the same
      success rule as untiled; B's base decided after this step). Details: [phase3.md](checkpoints/phase3.md), Step 7.
- [x] **Claude:** wrote the code, with tests: the anchor test, the tile-model fit, the three tiled A's, the closed
      loop, the analysis and `jobs/phase3_tiled.sh`. Commit and push first (the job's `git pull` needs it).
- [x] **Anchor test, the reference and the smallest window first** (done 22 December: **16 px passes**, so the other sizes were not needed) (2 runs, about 6 min), and look at `sheet.png`:

  ```bash
  runai-bgu submit python -n anchor-one -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && bash jobs/phase3_tiled.sh anchor --size 0 --size 16"
  ```

  Then the other three sizes (about 9 min):

  ```bash
  runai-bgu submit python -n anchor-rest -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && bash jobs/phase3_tiled.sh anchor"
  ```

  ```bash
  scp -r stavhad@bhn20:bokehfid/runs/phase3/anchor_test runs/phase3/
  ```

  The window size follows from the rule in phase3.md (`summary.json` says which). Tell Claude the size.
- [x] **Tile model** (done 22 December: held-out mean error 1.89 px, against 3.35 for D alone) (no GPU work, needs the depth of all four scenes, so it runs on the cluster; a minute or two).
      It can run while the anchor test runs:

  ```bash
  runai-bgu submit python -n tile-model -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && bash jobs/phase3_tiled.sh fit"
  ```

  ```bash
  scp stavhad@bhn20:bokehfid/runs/phase3/response/tile_model.json runs/phase3/response/
  scp stavhad@bhn20:bokehfid/runs/phase3/tile_model.png runs/phase3/
  ```

  Look at `tile_model.png` (three bands; does the "nothing sharp" band bend away from r = 2D?) and at the held-out
  numbers in the log: the same measure as in the tile analysis, where a boosted-tree model reached 2.1 px mean
  error against 3.4 px for D alone. This model has to be about as good, or it is not worth inverting.
- [x] **Closed loop, one scene first, then all 72 runs** (done 22 December, anchor size 16 px):

  ```bash
  runai-bgu submit python -n tiled-one -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && bash jobs/phase3_tiled.sh loop --scene texture_00 --anchor-px 64"
  ```

  Then the rest (54 runs, about 2 GPU-hours), and the analysis:

  ```bash
  runai-bgu submit python -n tiled-all -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && bash jobs/phase3_tiled.sh loop --anchor-px 64 && bash jobs/phase3_tiled.sh analyze"
  ```

  ```bash
  scp stavhad@bhn20:bokehfid/runs/phase3/closed_loop.csv runs/phase3/
  scp -r stavhad@bhn20:bokehfid/runs/phase3/closed_loop runs/phase3/
  scp stavhad@bhn20:bokehfid/runs/phase3/phase3_tiled_closed_loop.png reports/figures/
  ```
- [x] Judge each tiled A against the rule (22 December): **none of the three passes** (all fail at 30-56 px, where the
      near planes overshoot). All three are reported. **Tiled B starts from the tile-aware A** (students). Table:
      [phase3.md](checkpoints/phase3.md), Step 7, Results. **Phase 3 is finished.**

### The tiled B: B's second form (forward model), decided 22 December

Not the recipe that failed untiled. B now learns the blur BokehNet gives for a map (and the image, and for tiled the tiles'
lowest D), and is inverted at use time, as a smooth, capped correction of A's map. Design, decisions and both rules:
[phase4.md](checkpoints/phase4.md), "B, second form". First tested on the untiled data we have, while the tiled data is
collected. All of this can start now; nothing waits for Phase 3.

- [x] **Claude:** `forward_net.py`, `correct_B_forward`, `train_correction.py --kind forward`, `collect_train.py --tiled`,
      method `B_fwd` in the loop, `analyze_b_loop.py --b-method B_fwd`, tests.
- [x] **You:** confirm the overfit pass rule for F (plain error of r under 1 px in each band, 2-13 / 13-30 / 30-56 px, plus a
      look at the maps) before the overfit result is in.
- [x] **Tiled collection, one scene first** (done: 363 and 374 valid patches) (2 runs, about 6 min). Look at the PNG and the valid-patch count in the log:

  ```bash
  runai-bgu submit python -n tiled-collect-one -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 && bash jobs/collect_phase4.sh --tiled --count 1"
  ```

  Then all 240 runs (about 11 GPU-hours; resumable, the same command continues a stopped job):

  ```bash
  runai-bgu submit python -n tiled-collect -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 && bash jobs/collect_phase4.sh --tiled"
  ```

- [x] **Untiled test of the second form, overfit first** (done 22 December: overfit passes; trained, F is barely better than g, the inversion moves A's map by under 1%) (4 runs, 1000 epochs at lr 3e-3, a few minutes):

  ```bash
  runai-bgu submit python -n fwd-overfit -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 && python scripts/train_correction.py --kind forward --overfit-n 4 --epochs 1000 --lr 3e-3 --name fwd_overfit4"
  ```

  If it passes, the training (lr 1e-3, 100 epochs). The log's mae_B / mae_A per band answer "does F predict the measured
  blur better than g?":

  ```bash
  runai-bgu submit python -n fwd-train -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 && python scripts/train_correction.py --kind forward --name fwd_s0"
  ```

  ```bash
  scp -r stavhad@bhn20:bokehfid/runs/phase4/train/fwd_overfit4 stavhad@bhn20:bokehfid/runs/phase4/train/fwd_s0 runs/phase4/train/
  ```

  Then Claude looks at the inversion on 2 validation runs on the laptop.
- [x] ~~**Closed loop with the second form, one scene first**~~ Skipped (decided 22 December): it would give A's map again (2 runs), then all 36 (about 45 min):

  ```bash
  runai-bgu submit python -n fwd-loop-one -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 && bash jobs/phase4_forward_loop.sh --count 1"
  runai-bgu submit python -n fwd-loop -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 && bash jobs/phase4_forward_loop.sh"
  ```

  ```bash
  scp -r stavhad@bhn20:bokehfid/runs/phase4/val_loop_fwd runs/phase4/
  python scripts/analyze_b_loop.py --b-method B_fwd
  ```
- [x] **Tiled B's base is the tile-aware A** (decided 22 December: Phase 3's tile model, no refit). **Claude** built the
      tiled forward model on it, and the tiled closed loop (`closed_loop_val.py --tiled`, `analyze_b_loop.py --tiled`).
      No anchors: the tile-aware A has none. Design and the proposed rule: [phase4.md](checkpoints/phase4.md), "Tiled B".
- [ ] **Tiled collection** (running). **To go to sleep: one job does everything below** (waits for the collection, then the
      overfit test, training, the tile-aware A loop and the tiled B loop, about 3-4 GPU-hours after the collection; no
      one-scene-first look, but a crash on the first scene stops the loops). Submit it once; read
      `runs/phase4/tiled_pipeline.log` (it ends with a summary) in the morning:

  ```bash
  runai-bgu submit python -n tiled-pipeline -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 && bash jobs/phase4_tiled_pipeline.sh"
  ```

  Or by hand, when it has finished, in this order:

  1. The tile-aware A on the 36 validation runs: the bar for B (it does not need the training). One scene first (2 runs,
     about 5 min), look at the output, then all (about 75 min):

     ```bash
     runai-bgu submit python -n tiled-a-loop-one -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 && bash jobs/phase4_tiled_loop.sh A --count 1"
     runai-bgu submit python -n tiled-a-loop -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 && bash jobs/phase4_tiled_loop.sh A"
     ```

  2. The tiled forward model: overfit test (the same rule: error of r under 1 px in each band), then training:

     ```bash
     runai-bgu submit python -n fwd-tiled-overfit -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 && python scripts/train_correction.py --kind forward --data data/collect_tiled --overfit-n 4 --epochs 1000 --lr 3e-3 --name fwd_tiled_overfit4"
     runai-bgu submit python -n fwd-tiled-train -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 && python scripts/train_correction.py --kind forward --data data/collect_tiled"
     ```

     The log's mae_B / mae_A per band of r answer "does the network predict the measured blur better than the tile model?".
     If it does not, the tiled B stops there (as untiled did), and its loop is skipped.
  3. If it does: the tiled B loop, one scene first, then all, and the scoring:

     ```bash
     runai-bgu submit python -n fwd-tiled-loop-one -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 && bash jobs/phase4_tiled_loop.sh B --count 1"
     runai-bgu submit python -n fwd-tiled-loop -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 && bash jobs/phase4_tiled_loop.sh B"
     ```

     ```bash
     scp -r stavhad@bhn20:bokehfid/runs/phase4/val_loop_tiled stavhad@bhn20:bokehfid/runs/phase4/val_loop_tiled_fwd runs/phase4/
     python scripts/analyze_b_loop.py --tiled
     ```
- [ ] **Tiled Checkpoint 4 line**, after step 3 (or after the offline check, if the tiled B stops there).

## 3b. Phase 5 preparation (22 December; nothing here opens the test scenes)

Code written and tested on a CPU with made-up scenes: `src/bokehfid/metrics.py`, `src/bokehfid/evaluation.py`,
`scripts/evaluate_once.py`, `scripts/evaluate.py`, `scripts/summarize_phase5.py`, `jobs/eval_phase5.sh`. The GPU parts
(`evaluate_once.py`, the runs) have **not** run yet. Protocol draft: [phase5.md](checkpoints/phase5.md).

- [x] **You:** read [phase5.md](checkpoints/phase5.md), change what you disagree with (its three open items now have defaults), then
      commit and push it. Committed 22 December; the lens names are still checked on the cluster below. The scripts refuse to open `data/scenes/test` until it is committed and unchanged.
- [x] `reports/response/tile_model.json` is committed (the tiled methods read it from there).
- [x] Commit and push the Phase 5 code (the jobs' `git pull` needs it).
- [x] **Cluster check, no test images opened** (done 22 December; lens names and `lpips` fine; kept here as the record):

  ```bash
  ls ~/bokehfid/data/scenes/test/*/meta.json | wc -l
  python - <<'EOF'
  import json, glob
  for p in sorted(glob.glob("data/scenes/test/*/meta.json")):
      print(p.split("/")[-2], [c["name"] for c in json.load(open(p))["configs"]])
  EOF
  ```

  ```bash
  runai-bgu submit python -n lpips-check -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 && pip install lpips && python -c 'import lpips; lpips.LPIPS(net=\"alex\"); print(\"lpips ok\")'"
  ```
- [x] **After the protocol is committed.** One scene first, and look at the figure (untiled, then tiled; done):

  ```bash
  runai-bgu submit python -n eval-once-u -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 && bash jobs/eval_phase5.sh once --scene <scene-id> --config f1.5_N1.8 --seed 0 --mode untiled"
  ```
- [x] **Untiled evaluation** (4 methods, 256 runs, about 4.3 GPU-hours; done 23 December):

  ```bash
  runai-bgu submit python -n eval-untiled -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 && bash jobs/eval_phase5.sh run --mode untiled"
  ```
- [x] **Tiled evaluation** (done 23 December): the 4 methods without B (`p5-tiled-2`, 256 runs, about 9 GPU-hours), then B
      alone once Phase 4 delivered it (64 runs, 138 minutes). The B command, kept as the record:

  ```bash
  runai-bgu submit python -n p5-tiledb -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 && bash jobs/eval_phase5.sh run --mode tiled --method B --tiled-b"
  ```
- [x] **Phase 5 results, both modes**: drafted by Claude in [phase5.md](checkpoints/phase5.md) ("Results") and in the paper (Section 5.6),
      table in [phase5_table.md](phase5_table.md).
- [x] **Phase 5 [You] steps, drafted by Claude at the students' request (23 December):** the answers to Step 5, the one-sentence conclusion, the reflection
      answers and the exit checklist are in [phase5.md](checkpoints/phase5.md). **You:** read them and change what you disagree with. Look at `phase5_grid.png` (untiled; the tiled grid
      is looked at, see phase5.md).
- [ ] **Decide:** is the tiled finding (B helps the background, not the objects) enough as it stands, or do we want the loose-rule
      version (below) to see tilted near surfaces? Also whether to add B to the tiled one-scene figure (about 2 GPU-minutes).
- [x] **Checkpoint 5 and the Notion pages** (done 23 December: Phase 5, 6 and 7 pages and the main-page changelog): real lens names, one patch per image in the 30-56 px band,
      63% background patches, final run counts and times (about 16 GPU-hours for all of Phase 5).
- [ ] **Optional, decide when reading the paper: a loose-rule version of the blur metric** (paper.md, Section 5.6 callout). Students decide:
      whether to do it, the one setting (proposed: D may vary 20% inside a patch and 25% in the blur's reach), the control
      threshold (Blender's GT read the same way under about 0.5 px), and the bands. Then Claude writes the re-analysis script
      (reads saved outputs, writes `results_loose.csv`), the `--loose` summary, tests and the protocol entry; after `p5-tiled-2`
      it runs on the cluster as a CPU job (about 2 hours, `UNLOCK_TEST=True`); then the control is checked and it is written up.

- [ ] Validate `blur_size_error` against Phase 4's published numbers (untiled validation, refitted A: 0.69 / 1.69 / 3.75 px)
      once `runs/phase3/val_loop` is on the laptop. Not done.

## 4. For you, no GPU needed

- [ ] Read [paper.md](paper.md), and fill in the author names.
- [x] Interpret the first training pair (Figure 36) (Claude's draft, 22 December; check it): structure, or speckle? Write it in `phase4.md`, Step 3.
- [x] Answer Phase 4's three reflection questions (Claude's draft, 22 December; check it) in `phase4.md` (real photos; B wins on val but not on test; end to
      end through BokehNet). This and the line above are all that is left of untiled Phase 4.

## 5. For the meeting

- [ ] Show the [changelog](changelog.md).
- [ ] Agree on the two decisions (refit A, and which data B starts with) in section 2.
- [ ] **What should the final test compare?** Two modes × three methods doubles the runs. Decide before the test scenes are
      unlocked.
- [x] ~~Should the final test include a stronger lens?~~ Decided: no. Phase 5 uses the realistic lenses (≤ 56 px). The
      optional Phase 6 re-renders the same test scenes with stronger lenses.
- [ ] Phase 6: should the upper limit be D = 80 or 100? Decide before training on collect-c.

## 6. For Claude

- [x] Plot the gap runs.
- [ ] Keep the changelog up to date until Thursday.
- [x] Check "untiled is correct" on the finished collect-a and collect-b runs, once they are copied.
- [x] Update the Notion tutorial (Checkpoint 3, 22 December): ✅ on finished steps, Phases 3–6 for both modes.
- [x] Update the paper for both modes.
- [x] Write `correct_B` and the Step 7 closed loop (22 December; `scripts/closed_loop_val.py --methods B`, `scripts/analyze_b_loop.py`).
- [x] Write B's second form (forward model) and the tiled collection (22 December; see section 3).

## Done

- [x] collect-a and collect-b finished (untiled, D up to 33).
- [x] Phase 3 untiled: finished and copied to the laptop. Typical error about 1 px without a correction.
- [x] Correction A, untiled: the bias passes its success rule, the median error is a tie.
- [x] Untiled curve: rises up to D = 80 (209 px). Nothing reliable at D = 100.
- [x] Analysis of A and B for the tiled mode, from existing runs.

## Later, maybe

- Two stronger virtual lenses, to test the corrections above 56 px of blur (now Phase 6).
- Training B on 25% and 50% of the scenes, to see whether more data would help.
