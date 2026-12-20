#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# Create a virtual environment and install tensix-bfp-gptq (with optional ttnn extra).
set -euo pipefail

HERE=$(cd -- "$(dirname -- "$0")/.." && pwd)
VENV="${VENV:-$HERE/.venv}"
WITH_TTNN=0
RUN_CHECK=0

usage() {
    cat <<EOF
Usage: install.sh [--venv DIR] [--ttnn] [--check]

Options:
  --venv DIR   Virtual environment path (default: ./.venv)
  --ttnn       Install the ttnn extra (requires Python 3.12 on Linux x86_64)
  --check      Run pytest after installation
  -h, --help   Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --venv) VENV="${2:?Missing venv directory}"; shift 2 ;;
        --ttnn) WITH_TTNN=1; shift ;;
        --check) RUN_CHECK=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

EXTRAS="test"
PY_SPEC=""
if [[ $WITH_TTNN -eq 1 ]]; then
    if [[ "$(uname -s)-$(uname -m)" != "Linux-x86_64" ]]; then
        echo "install.sh: --ttnn requires Linux x86_64 with Python 3.12." >&2
        exit 1
    fi
    EXTRAS="ttnn,test"
    PY_SPEC="3.12"
fi

if command -v uv >/dev/null 2>&1; then
    if [[ ! -x "$VENV/bin/python" ]]; then
        if [[ -n "$PY_SPEC" ]]; then
            uv venv --python "$PY_SPEC" "$VENV"
        else
            uv venv "$VENV"
        fi
    fi
    uv pip install --python "$VENV/bin/python" -e "$HERE[$EXTRAS]"
else
    PY_BIN="python3"
    if [[ -n "$PY_SPEC" ]]; then PY_BIN="python3.12"; fi
    command -v "$PY_BIN" >/dev/null 2>&1 || { echo "Missing $PY_BIN (or install uv)." >&2; exit 1; }
    [[ -x "$VENV/bin/python" ]] || "$PY_BIN" -m venv "$VENV"
    "$VENV/bin/python" -m pip install --upgrade pip
    "$VENV/bin/python" -m pip install -e "$HERE[$EXTRAS]"
fi

if [[ $RUN_CHECK -eq 1 ]]; then
    "$VENV/bin/pytest" "$HERE"
fi

echo "Environment ready: source \"$VENV/bin/activate\""
