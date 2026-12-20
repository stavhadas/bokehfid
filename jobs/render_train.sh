#!/usr/bin/env bash
# Phase 4 Step 2: render the training scenes (AIF and depth only).
# Run as the command of a GPU job:
#   bash jobs/render_train.sh 6          # the 6 trial scenes; look at them before the full set
#   bash jobs/render_train.sh            # the full set: 120 scenes, train_0000 to train_0119
#   bash jobs/render_train.sh 60 60      # 60 scenes from number 60 on, to split the work over jobs
# Fetch the assets first, where there is internet: python scripts/fetch_polyhaven.py
# Scenes that already have meta.json are skipped; FORCE=1 renders them again.
set -uo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$REPO_ROOT"

N="${1:-120}"
FIRST="${2:-0}"
FORCE="${FORCE:-0}"
for value in "$N" "$FIRST"; do
    if ! [[ "$value" =~ ^(0|[1-9][0-9]*)$ ]]; then
        echo "usage: bash jobs/render_train.sh [number of scenes] [first scene]" >&2
        exit 2
    fi
done
ROOT=data/scenes/train
TIMES=runs/phase4/render_times.csv
mkdir -p runs/phase4 "$ROOT"
[ -f "$TIMES" ] || echo "scene,seconds,status" > "$TIMES"
failed=""

for ((index = FIRST; index < FIRST + N; index++)); do
    scene=$(printf 'train_%04d' "$index")
    out="$ROOT/$scene"
    if [ "$FORCE" != 1 ] && [ -f "$out/meta.json" ]; then
        echo "== $scene: already rendered, skipped"
        continue
    fi
    echo "== $scene"
    start=$SECONDS
    status=ok
    # Blender can exit with 0 after a Python error, so also check the file that is written last.
    if ! timeout 3600 bash jobs/blender_job_template.sh blender/make_train_scene.py -- \
            --scene-id "$scene" --seed $((1000 + index)) --out "$out" \
            || [ ! -f "$out/meta.json" ]; then
        status=FAILED
        failed="$failed $scene"
    fi
    echo "== $scene: $status after $((SECONDS - start)) s"
    echo "$scene,$((SECONDS - start)),$status" >> "$TIMES"
done

python scripts/write_split.py || failed="$failed write_split"
if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
echo "ALL DONE"
