#!/usr/bin/env bash
# Phase 4 Step 7: closed loop on the validation scenes, untiled, Correction B.
# Run as the command of a GPU job, after the code is committed and pushed:
#   bash jobs/phase4_closed_loop.sh --count 1   # one scene first (2 runs); look at the output
#   bash jobs/phase4_closed_loop.sh             # every validation run that is not done yet
# Arguments go to scripts/closed_loop_val.py. Resumable: finished runs are skipped. It needs the
# network from the training, runs/phase4/train/tv0_s0/best.pt (--b-checkpoint changes it).
# "none" and A are not run again: they come from the collection and from jobs/phase3_refit.sh.
# Writes only under runs/phase4/ (files left in reports/ would block the next git pull).
set -euo pipefail
export PYTHONUNBUFFERED=1

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p runs/phase4
echo "== $(date -Is) phase4_closed_loop.sh $*" >> runs/phase4/closed_loop.log
bash jobs/gpu_job_template.sh python scripts/closed_loop_val.py --methods B \
    --out runs/phase4/val_loop "$@" 2>&1 | tee -a runs/phase4/closed_loop.log
