#!/usr/bin/env bash
# Phase 4, tiled B: closed loop on the validation scenes with tiled BokehNet. Run as the command of a GPU
# job, after the code is committed and pushed and the tiled collection (jobs/collect_phase4.sh --tiled)
# is finished:
#   bash jobs/phase4_tiled_loop.sh A --count 1   # the tile-aware A, one scene first (2 runs); look at it
#   bash jobs/phase4_tiled_loop.sh A             # ... all 36 validation runs
#   bash jobs/phase4_tiled_loop.sh B --count 1   # the tiled forward model; needs its training first
#   bash jobs/phase4_tiled_loop.sh B
# Other arguments go to scripts/closed_loop_val.py --tiled. Resumable: finished runs are skipped.
#   A  writes runs/phase4/val_loop_tiled      (A_tile: the tile model of Phase 3, reports/response/)
#   B  writes runs/phase4/val_loop_tiled_fwd  (B_fwd, from runs/phase4/train/fwd_tiled_s0/best.pt)
# "none" is not run again: it is the tiled collection. A and B do not need each other to run.
set -euo pipefail
export PYTHONUNBUFFERED=1

cd "$(dirname "${BASH_SOURCE[0]}")/.."
which="${1:?usage: bash jobs/phase4_tiled_loop.sh A|B [closed_loop_val.py arguments]}"
shift
case "$which" in
    A) method=A_tile; out=runs/phase4/val_loop_tiled ;;
    B) method=B_fwd;  out=runs/phase4/val_loop_tiled_fwd ;;
    *) echo "first argument must be A or B" >&2; exit 2 ;;
esac
mkdir -p runs/phase4
echo "== $(date -Is) phase4_tiled_loop.sh $which $*" >> runs/phase4/tiled_loop.log
bash jobs/gpu_job_template.sh python scripts/closed_loop_val.py --tiled --methods "$method" \
    --out "$out" "$@" 2>&1 | tee -a runs/phase4/tiled_loop.log
