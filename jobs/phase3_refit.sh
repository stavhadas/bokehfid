#!/usr/bin/env bash
# Phase 3 Step 6: closed loop on the validation scenes, untiled, today's A vs the refitted A.
# Run as the command of a GPU job, after the refitted curve is committed and pushed:
#   bash jobs/phase3_refit.sh --count 1 --check-none   # one scene first, with "none" again; look
#   bash jobs/phase3_refit.sh                          # every validation run that is not done yet
# Arguments go to scripts/closed_loop_val.py. Resumable: finished runs are skipped.
# Writes only under runs/phase3/ (files left in reports/ would block the next git pull).
set -euo pipefail
export PYTHONUNBUFFERED=1

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p runs/phase3
echo "== $(date -Is) phase3_refit.sh $*" >> runs/phase3/refit.log
bash jobs/gpu_job_template.sh python scripts/closed_loop_val.py "$@" 2>&1 \
    | tee -a runs/phase3/refit.log
