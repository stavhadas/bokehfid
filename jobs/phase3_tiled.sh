#!/usr/bin/env bash
# Phase 3 Step 7, tiled: the anchor test, the tile model, and the closed loop for the three tiled A's.
# Run as the command of a GPU job, ONE stage per call; anything after the stage goes to its script:
#   bash jobs/phase3_tiled.sh anchor --size 0 --size 16     # the reference and the smallest window; look
#   bash jobs/phase3_tiled.sh anchor                        # every size not done yet
#   bash jobs/phase3_tiled.sh fit                           # the tile model (no GPU work, needs all scenes)
#   bash jobs/phase3_tiled.sh loop --scene texture_00 --anchor-px 64   # one scene first (18 runs)
#   bash jobs/phase3_tiled.sh loop --anchor-px 64           # all 72 runs
#   bash jobs/phase3_tiled.sh analyze                       # bands, the rule, the anchor cost, figure
# Resumable: finished runs are skipped. Writes only under runs/phase3/ (files left in reports/ would
# block the next git pull). Copy back: runs/phase3/anchor_test, runs/phase3/response/tile_model.json,
# runs/phase3/tile_model.png, runs/phase3/closed_loop.csv and runs/phase3/closed_loop (outputs).
set -euo pipefail
export PYTHONUNBUFFERED=1

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p runs/phase3
run() { bash jobs/gpu_job_template.sh python "$@"; }
stage="${1:-}"
[ $# -gt 0 ] && shift
{
    echo "== $(date -Is) phase3_tiled.sh $stage $*"
    case "$stage" in
        anchor) run scripts/anchor_test.py "$@" ;;
        fit) run scripts/fit_tile_model.py "$@" ;;
        loop) run scripts/closed_loop_calib.py --only tiled_A "$@" ;;
        analyze) run scripts/analyze_closed_loop.py \
                     --figure runs/phase3/phase3_closed_loop.png \
                     --tiled-figure runs/phase3/phase3_tiled_closed_loop.png "$@" ;;
        *) echo "usage: phase3_tiled.sh anchor|fit|loop|analyze [arguments for its script]"; exit 2 ;;
    esac
} 2>&1 | tee -a runs/phase3/tiled.log
