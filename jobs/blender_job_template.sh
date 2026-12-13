#!/usr/bin/env bash
# Run a Blender Python script, headless, with the project environment:
#   bash jobs/blender_job_template.sh blender/smoke_test.py
#   bash jobs/blender_job_template.sh blender/<script>.py -- <script args>
# Use this as the command of a batch job; the job itself must request the GPU.
# Install Blender first, once: bash scripts/install_blender.sh
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$REPO_ROOT"

if [ ! -f blender.sh ]; then
    echo "ERROR: ./blender.sh is missing. Run: bash scripts/install_blender.sh" >&2
    exit 1
fi
status=0
bash blender.sh -b -P "$@" || status=$?
# A crash report is written inside the job's container, which is gone once the job ends.
crash="${TMPDIR:-/tmp}/blender.crash.txt"
if [ "$status" -ne 0 ] && [ -f "$crash" ]; then
    echo "===== $crash (exit status $status) ====="
    cat "$crash"
fi
exit "$status"
