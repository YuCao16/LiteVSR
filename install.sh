#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "$SCRIPT_DIR"

if [ -z "${CONDA_PREFIX:-}" ] || [ "${CONDA_DEFAULT_ENV:-base}" = "base" ]; then
    echo "Activate a conda env first:" >&2
    echo "  conda create -n litevsr python=3.11 -y && conda activate litevsr" >&2
    exit 1
fi

git submodule update --init --recursive

# Drop the upstream re-exports so importing wan.modules.model doesn't cascade
# into image2video / speech2video / animate / T5 / tokenizers.
for WAN_DIR in src/Wan2.1 src/Wan2.2; do
    [ -d "$WAN_DIR" ] || continue
    for INIT in "$WAN_DIR/wan/__init__.py" "$WAN_DIR/wan/modules/__init__.py"; do
        [ -f "$INIT" ] && : > "$INIT" && echo "  slimmed: $INIT"
    done
done

python -m pip install --quiet uv
uv pip install . --extra-index-url https://download.pytorch.org/whl/cu121
echo
echo "Done. Enable extras with:"
echo "  uv pip install '.[flash]' --extra-index-url https://download.pytorch.org/whl/cu121"
echo "  uv pip install '.[scipy]'"
