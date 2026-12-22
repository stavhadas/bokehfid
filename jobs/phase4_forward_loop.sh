#!/usr/bin/env bash
# Phase 4, B's second form: closed loop on the validation scenes, untiled, with the forward model.
# Run as the command of a GPU job, after the code is committed and pushed:
#   bash jobs/phase4_forward_loop.sh --count 1   # one scene first (2 runs); look at the output
#   bash jobs/phase4_forward_loop.sh             # every validation run that is not done yet
# Arguments go to scripts/closed_loop_val.py. Resumable: finished runs are skipped. It needs the
# network from train_correction.py --kind forward, runs/phase4/train/fwd_s0/best.pt (a later
# --b-checkpoint overrides it). "none" and A are not run again: they come from the collection and
# from jobs/phase3_refit.sh. Writes only under runs/phase4/.
set -euo pipefail
export PYTHONUNBUFFERED=1

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p runs/phase4
echo "== $(date -Is) phase4_forward_loop.sh $*" >> runs/phase4/forward_loop.log
bash jobs/gpu_job_template.sh python scripts/closed_loop_val.py --methods B_fwd \
    --b-checkpoint runs/phase4/train/fwd_s0/best.pt --out runs/phase4/val_loop_fwd "$@" 2>&1 \
    | tee -a runs/phase4/forward_loop.log
