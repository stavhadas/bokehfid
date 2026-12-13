# Shared cluster environment. Source it, do not run it:  source jobs/env.sh
# Override any path by exporting the variable before sourcing.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Existing conda env (prefix install).
ENV_PREFIX="${ENV_PREFIX:-$HOME/env/bokehfid}"
export PATH="$ENV_PREFIX/bin:$PATH"

# Ignore packages in ~/.local, so only the env's packages are imported.
export PYTHONNOUSERSITE=1

# Model cache. The compute card lists no separate scratch disk; $HOME is on the
# large GPFS filesystem (/gpfs0), which persists between jobs.
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"

# HF_TOKEN from the git-ignored .env (tr drops Windows line endings).
if [ -f "$REPO_ROOT/.env" ]; then
    set -a
    source <(tr -d '\r' < "$REPO_ROOT/.env")
    set +a
fi
