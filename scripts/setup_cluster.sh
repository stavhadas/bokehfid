#!/usr/bin/env bash
# Phase 0 Step 4: install packages and download weights on the cluster.
# Run inside a GPU session, from anywhere:  bash scripts/setup_cluster.sh
# The conda env must already exist. Safe to run again: finished work is skipped.
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/../jobs/env.sh"
cd "$REPO_ROOT"

GENFOCUS_DIR="$REPO_ROOT/third_party/Genfocus"
PY="$ENV_PREFIX/bin/python"

# CUDA 12.6 wheels: they include the A100's architecture (sm_80), bring their own
# CUDA runtime, and need only an NVIDIA driver from the CUDA 12 generation
# (525 or newer), so they are safer on a shared cluster than CUDA 13 builds.
TORCH_INDEX="https://download.pytorch.org/whl/cu126"
TORCH_PINS=("torch==2.14.1+cu126" "torchvision==0.29.1+cu126")

step() { printf '\n=== %s ===\n' "$1"; }

step "1/7 Check the conda env"
if [ ! -x "$PY" ] || ! "$PY" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
    echo "ERROR: $ENV_PREFIX does not contain Python 3.12. Fix it with:" >&2
    echo "  conda install -p $ENV_PREFIX python=3.12 pip" >&2
    exit 1
fi
"$PY" --version

step "2/7 Install torch"
"$PY" -m pip install "${TORCH_PINS[@]}" --index-url "$TORCH_INDEX"

step "3/7 Genfocus submodule, its requirements, and our package"
if [ ! -f "$GENFOCUS_DIR/requirements.txt" ]; then
    git submodule update --init third_party/Genfocus
fi
# The torch pins are repeated so that no requirement can silently replace torch.
# accelerate is imported by Genfocus/pipeline/flux.py but not listed upstream.
# The container has no libGL.so.1, which opencv-python needs, so we install the
# headless build instead (same cv2 module, no GUI). Both share the cv2 folder, so
# if the GUI build is there, remove both before installing.
if "$PY" -m pip show -q opencv-python > /dev/null 2>&1; then
    "$PY" -m pip uninstall -y opencv-python opencv-python-headless
fi
REQUIREMENTS="$(mktemp)"
tr -d '\r' < "$GENFOCUS_DIR/requirements.txt" | grep -vx 'opencv-python' > "$REQUIREMENTS"
"$PY" -m pip install -r "$REQUIREMENTS" opencv-python-headless accelerate \
    "${TORCH_PINS[@]}" --extra-index-url "$TORCH_INDEX"
rm -f "$REQUIREMENTS"
"$PY" -m pip install -e ".[dev]"

step "4/7 HF_HOME"
mkdir -p "$HF_HOME"
echo "HF_HOME=$HF_HOME"
echo "Add this line to ~/.bashrc:"
echo "  export HF_HOME=\"$HF_HOME\""

step "5/7 Genfocus weights"
for file in bokehNet.safetensors deblurNet.safetensors checkpoints/depth_pro.pt; do
    if [ -f "$GENFOCUS_DIR/$file" ]; then
        echo "exists, skipping: $file"
    else
        "$PY" -c 'import sys; from huggingface_hub import hf_hub_download
hf_hub_download("nycu-cplab/Genfocus-Model", sys.argv[1], local_dir=sys.argv[2])' \
            "$file" "$GENFOCUS_DIR"
    fi
done

step "6/7 FLUX.1-dev (about 34 GB the first time)"
"$PY" - <<'PYEOF'
import sys

from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

try:
    # The two single-file checkpoints duplicate the diffusers folders that we load.
    path = snapshot_download(
        "black-forest-labs/FLUX.1-dev",
        ignore_patterns=["flux1-dev.safetensors", "ae.safetensors"],
    )
except (GatedRepoError, HfHubHTTPError) as error:
    sys.exit(
        "ERROR: cannot download FLUX.1-dev.\n"
        "  1. Accept the license at https://huggingface.co/black-forest-labs/FLUX.1-dev\n"
        "  2. Put a read token in .env as HF_TOKEN=... (or run: hf auth login)\n"
        f"Details: {error}"
    )
print(path)
PYEOF

step "7/7 Lock file and GPU check"
{
    echo "--extra-index-url $TORCH_INDEX"
    # Drop our editable package and conda's local build paths: neither can be reinstalled.
    "$PY" -m pip freeze --exclude-editable | grep -v '@ file://'
} > requirements.lock.txt
echo "wrote requirements.lock.txt"

command -v nvidia-smi > /dev/null &&
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
PYTHONPATH="$GENFOCUS_DIR" "$PY" - <<'PYEOF'
import sys

import torch

print("torch", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    sys.exit("ERROR: no GPU visible. Run this inside a GPU session.")
gpu = torch.cuda.get_device_properties(0)
print("device:", gpu.name)
print(f"memory: {gpu.total_memory / 1024**3:.1f} GiB")
if gpu.total_memory < 70 * 1024**3:
    print("WARNING: this session has only part of the A100. BokehNet needs about 45 GB:")
    print("         run it in a job with a whole GPU (-g 1).")

# Fail here, not in Step 5, if something Genfocus imports is broken.
import cv2
import depth_pro
from diffusers import FluxPipeline
from Genfocus.pipeline.flux import Condition, generate, seed_everything

print("Genfocus imports: OK")
PYEOF
