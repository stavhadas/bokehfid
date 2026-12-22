#!/usr/bin/env bash
# Phase 4, tiled B: everything that follows the tiled collection, in one job, so it can be submitted once
# (for example before going to sleep). It waits until the tiled collection (jobs/collect_phase4.sh --tiled)
# has finished, then runs in this order:
#   1. the overfit test of the tiled forward model (advisory: the verdict is printed, the pipeline goes on)
#   2. the training
#   3. the tile-aware A on the 36 validation runs: one scene first (a crash stops the loops here), then all
#   4. the tiled B on the 36 validation runs
# Each stage is logged and the log ends with a table of what worked: runs/phase4/tiled_pipeline.log
# (the logs of the stages themselves: runs/phase4/tiled_loop.log, runs/phase4/train/fwd_tiled_*/).
# Nothing here decides anything: whether the tiled B beats the tile model offline and in the loop is read
# from the results afterwards (bash jobs/phase4_tiled_pipeline.sh only runs them).
# Set WAIT_HOURS (default 16) for how long to wait for the collection. DRY_RUN=1 prints the stages only.
set -uo pipefail
export PYTHONUNBUFFERED=1

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p runs/phase4
LOG=runs/phase4/tiled_pipeline.log
say() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }
declare -A STATUS

# --- 0. wait for the collection ------------------------------------------------------------------
expected=$(( 2 * $(ls data/scenes/train/train_*/meta.json 2>/dev/null | wc -l) ))
if [ "$expected" -eq 0 ] && [ -z "${DRY_RUN:-}" ]; then
    say "no rendered training scenes in data/scenes/train: nothing to wait for"; exit 2
fi
collected() { ls data/collect_tiled/train_*_[01].json 2>/dev/null | wc -l; }
say "waiting for the tiled collection: $(collected) of $expected runs"
deadline=$(( $(date +%s) + ${WAIT_HOURS:-16} * 3600 ))
while [ -z "${DRY_RUN:-}" ] && [ "$(collected)" -lt "$expected" ]; do
    if [ "$(date +%s)" -gt "$deadline" ]; then
        say "gave up: only $(collected) of $expected runs after ${WAIT_HOURS:-16} h. The collection can be"
        say "continued (the same command resumes it); this pipeline can be submitted again."
        exit 3
    fi
    sleep 300
done
say "collection complete: $(collected) of $expected runs"

run() {  # run <stage name> <command...>: log it, run it, record how it went
    local name="$1"; shift
    say "== $name: $*"
    if [ -n "${DRY_RUN:-}" ]; then STATUS[$name]="dry run"; return 0; fi
    if "$@"; then STATUS[$name]="ok"; else STATUS[$name]="FAILED ($?)"; fi
    say "== $name: ${STATUS[$name]}"
    [ "${STATUS[$name]}" = "ok" ]
}
TRAIN="python scripts/train_correction.py --kind forward --data data/collect_tiled"

# --- 1. overfit test (advisory) --------------------------------------------------------------------
run overfit bash jobs/gpu_job_template.sh $TRAIN --overfit-n 4 --epochs 1000 --lr 3e-3 --name fwd_tiled_overfit4
if [ -z "${DRY_RUN:-}" ] && [ -f runs/phase4/train/fwd_tiled_overfit4/run.json ]; then
    verdict=$(python - <<'PY'
import json
best = json.load(open("runs/phase4/train/fwd_tiled_overfit4/run.json"))["best"]
bands = {k: best[k] for k in ("mae_B_2_13", "mae_B_13_30", "mae_B_30_56")}
ok = all(not v >= 1.0 for v in bands.values())   # a band without a valid patch is nan: not a failure
print(("PASS" if ok else "FAIL (a band is 1 px or more)") + " " + ", ".join(f"{k[6:]}: {v:.2f} px" for k, v in bands.items()))
PY
    )
    say "overfit verdict (rule: error of r under 1 px in every band): $verdict"
    STATUS[overfit_verdict]="$verdict"
fi

# --- 2. training -----------------------------------------------------------------------------------
run train bash jobs/gpu_job_template.sh $TRAIN

# --- 3. the tile-aware A on the validation scenes, one scene first -------------------------------
if run "A loop, one scene" bash jobs/phase4_tiled_loop.sh A --count 1; then
    run "A loop, all" bash jobs/phase4_tiled_loop.sh A
    # --- 4. the tiled B, if there is a trained network ---------------------------------------------
    if [ "${STATUS[train]:-}" = "ok" ] || [ -n "${DRY_RUN:-}" ]; then
        run "B loop, all" bash jobs/phase4_tiled_loop.sh B
    else
        say "B loop skipped: the training did not finish"
    fi
else
    say "the loops stop here: the first scene of the A loop failed (look at runs/phase4/tiled_loop.log)"
fi

# --- summary ---------------------------------------------------------------------------------------
say "SUMMARY"
for name in overfit overfit_verdict train "A loop, one scene" "A loop, all" "B loop, all"; do
    say "  $name: ${STATUS[$name]:-not run}"
done
