# Todo: until the next work meeting (Thursday, 24 December)

*Updated 2026-12-20, after the change of direction: corrections A and B now target the **tiled** mode, and untiled
BokehNet needs no correction. Details: [tiled_correction_analysis.md](experiments/tiled_correction_analysis.md),
[phase3.md](checkpoints/phase3.md), [phase4.md](checkpoints/phase4.md).*

**How to submit a job.** Use a new job name each time:

```bash
runai-bgu submit python -n <job-name> -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && <command>"
```

> collect-a and collect-b have finished, so `git pull` on the cluster is safe again.

## 1. Now

- [ ] **Check the collect runs:** `ls ~/bokehfid/data/collect/*.json | wc -l` on the cluster should give 240.
- [ ] **Copy them to the laptop** (very roughly 300 MB). They can't train a tiled B, but they can test "untiled is
      correct" on 120 cluttered scenes. From the repo folder on the laptop:

  ```bash
  scp -r stavhad@bhn20:bokehfid/data/collect data/
  scp stavhad@bhn20:bokehfid/runs/phase4/collect.log runs/phase4/
  ```
- [ ] **Send the first gap run** (section 2). It doesn't have to wait for the copy.

## 2. Next experiment: the gap runs

Can a tile with nothing sharp in it be blurred by 12 to 50 px? Constant maps, tiled, D = 12, 15, 18 and 22, on 2
textures, seed 0. About 25 GPU-minutes in total, with a script we already have.

- [ ] Send **one** run (about 3 minutes plus model loading):

  ```bash
  runai-bgu submit python -n tiled-gap-one -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && python scripts/probe_once.py --seed 0 --out-root runs/phase3/tiled_gap --run data/scenes/calib/card_00:const:15"
  ```
- [ ] Look at `runs/phase3/tiled_gap/card_00_const_L15_s0/sheet.png`. Is the blur even, or does it change from tile
      to tile?
- [ ] Send the other 7:

  ```bash
  runai-bgu submit python -n tiled-gap-rest -c 8 -m 64Gi -g 1 --conda bokehfid --backoff-limit 0 -- "cd ~/bokehfid && git pull && source jobs/env.sh && python scripts/probe_once.py --seed 0 --out-root runs/phase3/tiled_gap --run data/scenes/calib/card_00:const:12 --run data/scenes/calib/card_00:const:18 --run data/scenes/calib/card_00:const:22 --run data/scenes/calib/card_01:const:12 --run data/scenes/calib/card_01:const:15 --run data/scenes/calib/card_01:const:18 --run data/scenes/calib/card_01:const:22"
  ```
- [ ] Copy the results, from the repo folder on the laptop: `scp -r stavhad@bhn20:bokehfid/runs/phase3/tiled_gap runs/phase3/`
- [ ] Read the result together:

  | If the blur | Then |
  | --- | --- |
  | rises gradually from D = 12 to 22 | go to section 3 |
  | jumps from almost sharp to very blurred | no correction can reach the sizes between. Stop here: the result is the tile rule, and the advice to run untiled |

## 3. Only if the blur rises gradually: the tile-aware A

It uses the wanted blur and the lowest wanted blur in the same tile.

- [ ] **Claude:** propose the method and its success rule. **You:** agree on them before seeing any results.
- [ ] **Claude:** write it, with tests.
- [ ] Run one scene and look at it, then all 4 calibration scenes (24 runs, about 1.1 GPU-hours).
- [ ] Compare with: no correction (4.5 px mean error), the prediction (2.1 px) and untiled (1.5 px).

## 4. Only after that: decide on B

- [ ] Is B worth about 11 GPU-hours of new tiled runs? It has to beat the tile-aware A.
- [ ] If yes, **Claude** first:
      - fixes the overfit test, which failed twice (the error of D fell only from 8.8 to 6.9)
      - gives B an input that shows where the tiles are
      - adapts the data collection to tiled runs

## 5. For you, no GPU needed

- [ ] Read [paper.md](paper.md), and fill in the author names.
- [ ] Interpret the first training pair (Figure 34): structure, or speckle? Write it in `phase4.md`, Step 3.

## 6. For the meeting

- [ ] Show the [changelog](changelog.md).
- [ ] **Why correct the tiled mode, if turning the tiles off works better and is faster?** Agree on an answer. One
      option: tiling is the Genfocus default, and larger images may need it.
- [ ] What should the final test compare: tiled, tiled with correction, and untiled? Decide before the test
      scenes are unlocked.

## 7. For Claude

- [ ] Plot the gap runs when they arrive, next to the known points at D = 10 and D = 30.
- [ ] Keep the changelog up to date until Thursday.
- [ ] Check "untiled is correct" on the finished collect-a and collect-b runs, once they are copied.
- [ ] Run Checkpoint 3, so that Notion matches the new direction, when you ask for it.
- [ ] Rewrite the paper's section 4.5 and its pending tables once the plan for B is settled.

## Done

- [x] collect-a and collect-b finished (untiled, D up to 33).
- [x] Phase 3 untiled: finished and copied to the laptop. Typical error about 1 px without a correction.
- [x] Correction A, untiled: the bias passes its success rule, the median error is a tie.
- [x] Untiled curve: rises up to D = 80 (209 px). Nothing reliable at D = 100.
- [x] Decision: untiled needs no correction. A and B target the tiled mode.
- [x] Analysis of A and B for the tiled mode, from existing runs.

## Dropped for now: the untiled plan for B

**Don't send these.** They only matter if we go back to correcting untiled runs. The old commands are in the git
history of this file (commit `e3e4d7d`).

- Measuring the 240 runs again, collect-c (120 runs at large D), and the three training runs for λ.
- Camera 2 up to D = 80 or 100, Correction A stopping at D = 80, and its refit on the training scenes (A2).
- The two stronger virtual lenses, `correct_B`, and training on 25% and 50% of the scenes.
