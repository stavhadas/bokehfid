#!/usr/bin/env bash
# Phase 2 Step 4: the probe sweep: 50 runs, about 2 hours (about 112 s of BokehNet and 30 s of
# measuring per run). Run as the command of a GPU job:
#   bash jobs/sweep_phase2.sh                       # everything not done yet
#   bash jobs/sweep_phase2.sh --only grid --limit 1 # one run first, to look at it
# Arguments go to scripts/sweep_probe.py. It is resumable: finished runs are skipped, so the
# same command continues a sweep that was stopped. The log is appended to
# runs/phase2/sweep/sweep.log.
set -euo pipefail
export PYTHONUNBUFFERED=1

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p runs/phase2/sweep
echo "== $(date -Is) sweep_phase2.sh $*" >> runs/phase2/sweep/sweep.log
bash jobs/gpu_job_template.sh python scripts/sweep_probe.py "$@" 2>&1 \
    | tee -a runs/phase2/sweep/sweep.log
