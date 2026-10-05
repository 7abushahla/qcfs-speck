#!/usr/bin/env bash
# Build Speck-thesis/.venv: sinabs (fork, pinned commit), samna (closed binary, includes
# Specksim), NIR, and spikingjelly's NIR exporter (pinned commit).
# Run from the repository root:  bash Speck-thesis/setup_env.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_VERSION=3.11.15
VENV=Speck-thesis/.venv
PY="$VENV/bin/python"
SAMNA_VERSION=0.48.6
# SynSense's package registry. The PyPI "samna" is a 15 KB stub that runs
# `pip install` from this index at import time; installing from it directly skips that.
SAMNA_INDEX=https://gitlab.com/api/v4/projects/27423070/packages/pypi/simple

# The commits the thesis repository's submodules held at the copy point (docs/THESIS_COPY_POINT.txt).
# sinabs: fork 7abushahla/sinabs at tag v3.1.3. spikingjelly: upstream, no fork exists.
SINABS_GIT="git+https://github.com/7abushahla/sinabs@d84078e0af1bc40f716b61de199880bd8713bd2d"
SPIKINGJELLY_GIT="git+https://github.com/fangwei123456/spikingjelly@b7fcbb065f918b5e30ea2192c91f72cafc5d6171"

uv venv --python "$PYTHON_VERSION" "$VENV"

OS="$(uname -s)"
ARCH="$(uname -m)"
FULL_STACK=1
if [[ "$OS" == "Linux" ]]; then
    # CPU build: Specksim and the dev kit need no CUDA.
    uv pip install --python "$PY" torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
elif [[ "$OS" == "Darwin" && "$ARCH" == "arm64" ]]; then
    uv pip install --python "$PY" torch==2.7.1
elif [[ "$OS" == "Darwin" && "$ARCH" == "x86_64" ]]; then
    # PyTorch stopped publishing Intel macOS wheels at 2.2.2. The spikingjelly
    # pinned commit needs torch >= 2.4, so its NIR exporter is not installed here.
    uv pip install --python "$PY" torch==2.2.2
    FULL_STACK=0
else
    echo "Unsupported platform: $OS $ARCH" >&2
    exit 1
fi

uv pip install --python "$PY" -r Speck-thesis/requirements.txt
uv pip install --python "$PY" --no-deps "samna==$SAMNA_VERSION" --index-url "$SAMNA_INDEX"
uv pip install --python "$PY" --no-deps "$SINABS_GIT"
if [[ "$FULL_STACK" == 1 ]]; then
    uv pip install --python "$PY" --no-deps "$SPIKINGJELLY_GIT"
fi

echo
echo "Environment ready: $VENV (full stack: $FULL_STACK)"
echo "Verify with: $PY Speck-thesis/verify_env.py"
