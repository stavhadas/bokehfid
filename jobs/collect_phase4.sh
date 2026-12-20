#!/usr/bin/env bash
# Phase 4 Step 3: run BokehNet on the training scenes (2 cameras each) and measure the blur.
# Run as the command of a GPU job, after jobs/render_train.sh:
#   bash jobs/collect_phase4.sh --count 1             # one scene first; look at it
#   bash jobs/collect_phase4.sh                       # every rendered scene that is not done yet
#   bash jobs/collect_phase4.sh --first 0 --count 60  # or split over two jobs:
#   bash jobs/collect_phase4.sh --first 60 --count 60
# Arguments go to scripts/collect_train.py. It is resumable: finished runs are skipped, so the same
# command continues a job that was stopped. The log is appended to runs/phase4/collect.log.
set -euo pipefail
export PYTHONUNBUFFERED=1

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p runs/phase4
echo "== $(date -Is) collect_phase4.sh $*" >> runs/phase4/collect.log
bash jobs/gpu_job_template.sh python scripts/collect_train.py "$@" 2>&1 \
    | tee -a runs/phase4/collect.log
