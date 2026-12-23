#!/usr/bin/env bash
# Phase 5: the final evaluation on the locked test scenes. Run as the command of a GPU job, ONLY after
# reports/checkpoints/phase5.md is committed and pushed (the script refuses otherwise):
#   bash jobs/eval_phase5.sh once --scene <id> --config f1.5_N1.8 --mode untiled   # one scene first; look at it
#   bash jobs/eval_phase5.sh run --mode untiled           # untiled: 4 methods, 256 runs, about 4.3 GPU-hours
#   bash jobs/eval_phase5.sh run --mode tiled             # tiled: 4 methods now, B when Phase 4 delivers it
#   bash jobs/eval_phase5.sh summarize                    # tables and figures
#   bash jobs/eval_phase5.sh closeups                     # pictures for the paper's close-ups (saved outputs only)
# Resumable: finished runs are skipped, so the same command continues a stopped job. Writes only under
# runs/phase5/ (copy back: runs/phase5/results.csv and, for the figures, the run folders).
set -euo pipefail
export PYTHONUNBUFFERED=1
export UNLOCK_TEST=True

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p runs/phase5
stage="${1:?usage: bash jobs/eval_phase5.sh once|run|summarize|closeups [arguments for its script]}"
shift
{
    echo "== $(date -Is) eval_phase5.sh $stage $*"
    case "$stage" in
        once) bash jobs/gpu_job_template.sh python scripts/evaluate_once.py "$@" ;;
        run) bash jobs/gpu_job_template.sh python scripts/evaluate.py "$@" ;;
        summarize) bash jobs/gpu_job_template.sh python scripts/summarize_phase5.py "$@" ;;
        closeups) bash jobs/gpu_job_template.sh python scripts/reports/phase5_closeup_panels.py "$@" ;;
        *) echo "unknown stage $stage (once, run, summarize or closeups)"; exit 2 ;;
    esac
} 2>&1 | tee -a runs/phase5/eval.log
