#!/usr/bin/env bash
# Phase 5: the final evaluation in one job per mode, so it can be submitted once (for example before going to
# sleep). Submit the three jobs together; they run in parallel and the last one waits for the other two:
#   bash jobs/phase5_pipeline.sh untiled    # one-scene check, then all untiled runs
#   bash jobs/phase5_pipeline.sh tiled      # one-scene check, then all tiled runs (the methods that exist)
#   bash jobs/phase5_pipeline.sh summary    # waits until every planned run is done, then table and figures
# Mode jobs run in this order, and stop at the first stage that fails (a crash in the check costs minutes, not hours):
#   1. the one-scene check (scripts/evaluate_once.py): renders every method of the mode on one scene and measures
#      them with the same code as the full run. The figure: runs/phase5/phase5_once_<mode>.png. LOOK AT IT.
#   2. the full run (scripts/evaluate.py), resumable: the same job can be submitted again.
# Nothing here decides anything. Whether the figure looks right, and whether the results mean what we hoped,
# is read afterwards. A figure that runs but looks wrong is not caught here.
# The test scenes open only with UNLOCK_TEST=True (set here) and a committed, unchanged
# reports/checkpoints/phase5.md; the scripts refuse otherwise. Do not push code while the jobs run: every
# run records the git commit.
# Log: runs/phase5/pipeline_<mode>.log has the stage lines only. The scripts' own output (one line per run, with the
# time left) is the job's log: runai-bgu logs <job name>. (runs/phase5/eval.log belongs to jobs/eval_phase5.sh, not this.)
# TILED_B=1 adds the tiled B to the plan (only after the students decide that it enters the test).
# SCENE (default cafe_table) is the scene of the check. WAIT_HOURS (default 16): how long summary waits.
# DRY_RUN=1 prints the stages only.
set -uo pipefail
export PYTHONUNBUFFERED=1
export UNLOCK_TEST=True

cd "$(dirname "${BASH_SOURCE[0]}")/.."
which="${1:?usage: bash jobs/phase5_pipeline.sh untiled|tiled|summary}"
case "$which" in untiled|tiled|summary) ;; *) echo "first argument must be untiled, tiled or summary" >&2; exit 2 ;; esac
mkdir -p runs/phase5
LOG=runs/phase5/pipeline_$which.log
say() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }
declare -A STATUS

run() {  # run <stage name> <command...>: log it, run it, record how it went; fails if the stage failed
    local name="$1"; shift
    say "== $name: $*"
    if [ -n "${DRY_RUN:-}" ]; then STATUS[$name]="dry run"; return 0; fi
    if "$@"; then STATUS[$name]="ok"; else STATUS[$name]="FAILED ($?)"; fi
    say "== $name: ${STATUS[$name]}"
    [ "${STATUS[$name]}" = "ok" ]
}
gpu() { bash jobs/gpu_job_template.sh python "$@"; }

if [ "$which" = "summary" ]; then
    # --- wait for every planned run (the plan counts only the methods that can run today) -------------------
    progress() { python scripts/evaluate.py --dry-run | sed -n 's/.*plan \([0-9]*\) runs: \([0-9]*\) done.*/\1 \2/p'; }
    deadline=$(( $(date +%s) + ${WAIT_HOURS:-16} * 3600 ))
    while [ -z "${DRY_RUN:-}" ]; do
        read -r total done_ <<< "$(progress)"
        say "runs done: ${done_:-?} of ${total:-?}"
        [ -n "${total:-}" ] && [ "$done_" -ge "$total" ] && break
        if [ "$(date +%s)" -gt "$deadline" ]; then
            say "gave up after ${WAIT_HOURS:-16} h with ${done_:-?} of ${total:-?} runs. Finish them, then submit this again."
            exit 3
        fi
        sleep 300
    done
    run summary gpu scripts/summarize_phase5.py --grid --table runs/phase5/phase5_table.md --figures runs/phase5/figures
else
    SCENE="${SCENE:-cafe_table}"
    if run "check (one scene)" gpu scripts/evaluate_once.py --scene "$SCENE" --config f1.5_N1.8 --seed 0 \
            --mode "$which" --out "runs/phase5/phase5_once_$which.png"; then
        run "all runs" gpu scripts/evaluate.py --mode "$which"
    else
        say "the full run does not start: the check failed (look at runs/phase5/eval.log)"
    fi
fi

say "SUMMARY ($which)"
bad=0
for name in "check (one scene)" "all runs" summary; do
    [ -n "${STATUS[$name]:-}" ] || continue
    say "  $name: ${STATUS[$name]}"
    case "${STATUS[$name]}" in FAILED*) bad=1 ;; esac
done
[ "$which" = "summary" ] || [ -n "${STATUS[all runs]:-}" ] || bad=1
exit $bad
