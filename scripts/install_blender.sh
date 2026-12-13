#!/usr/bin/env bash
# Phase 1 Step 2: install the portable Blender LTS without root.
# Run in a shell with internet (the interactive session):  bash scripts/install_blender.sh
# Safe to run again: finished work is skipped.
# Another version:  BLENDER_VERSION=x.y.z bash scripts/install_blender.sh
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/../jobs/env.sh"

BLENDER_VERSION="${BLENDER_VERSION:-5.2.5}"
# The compute card lists no scratch disk, so this is normally under $HOME (GPFS).
BLENDER_ROOT="${SCRATCH:-$HOME}/blender"
NAME="blender-$BLENDER_VERSION-linux-x64"
BLENDER_DIR="$BLENDER_ROOT/$NAME"
LIBS="$BLENDER_ROOT/libs"
RELEASE_URL="https://download.blender.org/release/Blender${BLENDER_VERSION%.*}"

step() { printf '\n=== %s ===\n' "$1"; }

fetch() { # url destination
    if command -v curl > /dev/null; then
        curl -fL --retry 3 -o "$2" "$1"
    else
        wget -O "$2" "$1"
    fi
}

mkdir -p "$BLENDER_ROOT/downloads"

step "1/4 Download and unpack $NAME"
if [ -x "$BLENDER_DIR/blender" ]; then
    echo "exists, skipping: $BLENDER_DIR"
else
    cd "$BLENDER_ROOT/downloads"
    fetch "$RELEASE_URL/blender-$BLENDER_VERSION.sha256" checksums.sha256
    if [ ! -f "$NAME.tar.xz" ]; then
        # Download under another name, so an interrupted download is not taken as complete.
        fetch "$RELEASE_URL/$NAME.tar.xz" "$NAME.tar.xz.part"
        mv "$NAME.tar.xz.part" "$NAME.tar.xz"
    fi
    if ! grep -F "$NAME.tar.xz" checksums.sha256 | sha256sum -c -; then
        echo "ERROR: checksum mismatch. Delete $PWD/$NAME.tar.xz and run again." >&2
        exit 1
    fi
    echo "unpacking..."
    rm -rf unpack && mkdir unpack
    tar -xJf "$NAME.tar.xz" -C unpack
    rm -rf "$BLENDER_DIR"
    mv "unpack/$NAME" "$BLENDER_DIR"
    rmdir unpack
    rm "$NAME.tar.xz"
fi

step "2/4 System libraries from conda-forge"
# The container has no libGL or X11 libraries, which Blender loads even with no screen.
if [ -f "$LIBS/lib/libGL.so.1" ]; then
    echo "exists, skipping: $LIBS"
else
    "${CONDA_EXE:-conda}" create -y -p "$LIBS" --override-channels -c conda-forge \
        libgl libegl libxkbcommon \
        xorg-libx11 xorg-libxext xorg-libxrender xorg-libxi xorg-libxfixes \
        xorg-libxxf86vm xorg-libsm xorg-libice
fi

step "3/4 Check for missing libraries"
MISSING="$(LD_LIBRARY_PATH="$LIBS/lib:$BLENDER_DIR/lib" ldd "$BLENDER_DIR/blender" |
    grep 'not found' || true)"
if [ -n "$MISSING" ]; then
    echo "ERROR: Blender still misses these libraries:" >&2
    echo "$MISSING" >&2
    exit 1
fi
echo "none missing"

step "4/4 Wrapper $REPO_ROOT/blender.sh"
cat > "$REPO_ROOT/blender.sh" <<EOF
#!/usr/bin/env bash
# Written by scripts/install_blender.sh. Do not edit.
export LD_LIBRARY_PATH="$LIBS/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
# A Python script that raises must fail the job.
exec "$BLENDER_DIR/blender" --python-exit-code 1 "\$@"
EOF
chmod +x "$REPO_ROOT/blender.sh"
bash "$REPO_ROOT/blender.sh" --version
