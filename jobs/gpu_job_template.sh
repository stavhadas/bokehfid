#!/usr/bin/env bash
# Run a command on the GPU with the project environment:
#   bash jobs/gpu_job_template.sh python -m pytest
# Use this as the command of a batch job; the job itself must request the GPU.
# Upstream Genfocus scripts must run from their own folder:
#   bash jobs/gpu_job_template.sh bash -c 'cd third_party/Genfocus && python Inference_bokehNet.py -h'
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$REPO_ROOT"
exec "$@"
