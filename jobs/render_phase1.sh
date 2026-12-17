#!/usr/bin/env bash
# Phase 1 Step 7: render the calibration and test scenes, then validate the ruler.
# Run as the command of a GPU job:
#   bash jobs/render_phase1.sh             # everything
#   bash jobs/render_phase1.sh preview     # only quick AIF previews of the 8 test scenes
#   bash jobs/render_phase1.sh cards       # Phase 2: the 4 texture cards card_00..03
#   bash jobs/render_phase1.sh boards      # Phase 2: probe boards, 8/16 px balls on black/grey
# Fetch the assets first, where there is internet: python scripts/fetch_polyhaven.py
# Scenes that already have meta.json are skipped; FORCE=1 renders them again.
# ONLY="name name" renders just those scenes (and skips the validation).
set -uo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$REPO_ROOT"

MODE="${1:-all}"
FORCE="${FORCE:-0}"
ONLY="${ONLY:-}"
TEST_SCENES="living_room_corner desk_with_lamp garden_path kitchen_counter
             workshop_bench cafe_table patio_plants study_shelf"
TIMES=runs/phase1/render_times.csv
mkdir -p runs/phase1
[ -f "$TIMES" ] || echo "scene,group,seconds,status" > "$TIMES"
failed=""

wanted() { [ -z "$ONLY" ] || [[ " $ONLY " == *" $1 "* ]]; }

# run <scene> <group> <out dir> <script> <script args...>
run() {
    local scene=$1 group=$2 out=$3 script=$4
    shift 4
    wanted "$scene" || return 0
    if [ "$FORCE" != 1 ] && [ -f "$out/meta.json" ]; then
        echo "== $scene: already rendered, skipped"
        return 0
    fi
    echo "== $scene ($group)"
    local start=$SECONDS status=ok
    if ! timeout 7200 bash jobs/blender_job_template.sh "$script" -- "$@" --out "$out"; then
        status=FAILED
        failed="$failed $scene"
    fi
    echo "== $scene: $status after $((SECONDS - start)) s"
    echo "$scene,$group,$((SECONDS - start)),$status" >> "$TIMES"
}

test_scenes() {
    # The seed of each scene is its place in the list, so ONLY does not change it.
    local seed=100 scene
    for scene in $TEST_SCENES; do
        if [ "$MODE" = preview ]; then
            run "$scene" preview "runs/phase1/preview/$scene" blender/make_test_scene.py \
                --scene-id "$scene" --seed "$seed" --preview
        else
            run "$scene" test "data/scenes/test/$scene" blender/make_test_scene.py \
                --scene-id "$scene" --seed "$seed"
        fi
        seed=$((seed + 1))
    done
}

case "$MODE" in
    all)
        for seed in 0 1 2; do
            run "points_0$seed" calib "data/scenes/calib/points_0$seed" \
                blender/make_calib_scene.py --kind points --scene-id "points_0$seed" --seed "$seed"
        done
        for seed in 0 1 2 3; do
            run "texture_0$seed" calib "data/scenes/calib/texture_0$seed" \
                blender/make_calib_scene.py --kind texture --scene-id "texture_0$seed" \
                --seed "$seed"
        done
        test_scenes
        ;;
    preview) test_scenes ;;
    cards)
        # Phase 2 Step 2: texture cards (AIF + depth only) for probe mode.
        for seed in 0 1 2 3; do
            run "card_0$seed" calib "data/scenes/calib/card_0$seed" \
                blender/make_calib_scene.py --kind card --scene-id "card_0$seed" --seed "$seed"
        done
        ;;
    boards)
        # Phase 2 Step 3 round 2: points_00's layout (seed 0) with bigger spheres, on black and
        # dark grey, AIF + depth only.
        for size in 08 16; do
            for background in black grey; do
                run "board_${size}px_$background" calib \
                    "data/scenes/calib/board_${size}px_$background" \
                    blender/make_calib_scene.py --kind points --aif-only --seed 0 \
                    --scene-id "board_${size}px_$background" --point-px "${size#0}" \
                    --background "$background"
            done
        done
        ;;
    *) echo "usage: bash jobs/render_phase1.sh [preview|cards|boards]" >&2; exit 2 ;;
esac

if [ "$MODE" = all ] && [ -z "$ONLY" ]; then
    echo "== validating the ruler on the calibration scenes"
    python scripts/validate_ruler.py || failed="$failed validate_ruler"
    python scripts/browse_scenes.py || failed="$failed browse_scenes"
fi

if [ -n "$failed" ]; then
    echo "FAILED:$failed"
    exit 1
fi
echo "ALL DONE"
