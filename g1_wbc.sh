#!/usr/bin/env bash
# Optional G1 simulation using the SONIC controller and FluxBisim kitchen.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export WBC_ROOT="$root/wbc"
usage() {
    echo 'Usage: ./g1_wbc.sh {setup|capture|eval} [options]'
    echo '  setup    Check and link the FluxBisim scene assets'
    echo '  capture  Start the Isaac Sim 6 recorder for PICO demonstrations'
    echo '  eval     Run closed-loop evaluation (--model pi05|gr00t --output-dir DIR)'
}
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    setup|capture|eval) mode="$1"; shift ;;
    *) usage >&2; exit 2 ;;
esac

if [[ ! -f "$WBC_ROOT/run_wbc_kitchen.sh" ]]; then
    echo 'Initialize the controller with: git submodule update --init --depth 1 -- wbc' >&2
    exit 1
fi

# The relative references in kitchen.usda resolve through wbc/FluxBisim/assets.
# Reuse existing downloads and never replace a standalone WBC asset directory.
if [[ "$mode" == setup ]]; then
    for file in environments/KitchenRoom/kitchen_room.usd pick_place_fruit/plate/base.usd; do
        if [[ ! -s "$root/assets/$file" ]]; then
            echo "Missing $root/assets/$file. See docs/g1_wbc.md for the asset download." >&2
            exit 1
        fi
    done
    target="$WBC_ROOT/FluxBisim/assets"
    if [[ ! "$target" -ef "$root/assets" ]]; then
        if [[ -e "$target" || -L "$target" || -L "$WBC_ROOT/FluxBisim" ]]; then
            echo "Refusing to overwrite an existing WBC asset path: $target" >&2
            exit 1
        fi
        mkdir -p "$WBC_ROOT/FluxBisim"
        ln -sT ../../assets "$target"
    fi
    echo "G1 kitchen assets ready: $root/assets"
    exit 0
fi

if [[ "$mode" == capture ]]; then
    exec bash "$WBC_ROOT/scripts/run-token-capture.sh" "$@"
fi

# Support FluxVLA/FluxBisim/wbc and the sibling repository layout.
if [[ -z "${FLUXVLA_REPO_ROOT:-}" && -f "$root/../fluxvla/__init__.py" ]]; then
    export FLUXVLA_REPO_ROOT="$(cd "$root/.." && pwd)"
fi
FLUXVLA_REPO_ROOT="$(python3 "$WBC_ROOT/scripts/fluxvla_path.py")"
export FLUXVLA_REPO_ROOT
python="${VLA_PYTHON:-$FLUXVLA_REPO_ROOT/.venv-inference/bin/python}"
if [[ ! -x "$python" ]]; then
    echo "Missing FluxVLA interpreter: $python. Set VLA_PYTHON or see docs/g1_wbc.md." >&2
    exit 1
fi
exec "$python" "$WBC_ROOT/scripts/eval_wbc_motion78_auto.py" "$@"
