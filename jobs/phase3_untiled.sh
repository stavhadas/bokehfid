#!/usr/bin/env bash
# Phase 3, untiled: repeat the sweep, fit the curve, run the closed loop on all calibration scenes.
# Run as the command of a GPU job:
#   bash jobs/phase3_untiled.sh          # everything: sweep, fit, loop
#   bash jobs/phase3_untiled.sh sweep    # or single stages: sweep | fit | loop
# Resumable: finished runs are skipped, so the same command continues a job that was stopped.
# A failed run stops the job before the next stage, so a curve is never fitted on a partial sweep.
# Writes only under runs/phase3/ (files left in reports/ would block the next git pull).
set -euo pipefail
export PYTHONUNBUFFERED=1

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p runs/phase3
run() { bash jobs/gpu_job_template.sh python "$@"; }
stages=("$@")
[ ${#stages[@]} -gt 0 ] || stages=(sweep fit loop)
{
    echo "== $(date -Is) phase3_untiled.sh ${stages[*]}"
    for stage in "${stages[@]}"; do
        case "$stage" in
            sweep) run scripts/sweep_probe.py --untiled ;;
            fit) run scripts/analyze_response.py --untiled ;;
            loop) run scripts/closed_loop_calib.py
                  run scripts/analyze_closed_loop.py --figure runs/phase3/phase3_closed_loop.png ;;
            *) echo "unknown stage $stage (sweep, fit or loop)"; exit 2 ;;
        esac
    done
} 2>&1 | tee -a runs/phase3/untiled.log
