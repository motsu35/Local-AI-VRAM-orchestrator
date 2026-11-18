#!/bin/bash
# Symlinks the orchestrator plugins into the Stability Matrix packages.
# Re-run after reinstalling a package. Pass --uninstall to remove the links.
set -euo pipefail
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
PACKAGES="$(readlink -f "$HERE/../../../sm/Data/Packages")"

link() {  # link <source> <target-dir> <name>
    local src="$1" dir="$2" name="$3"
    if [ ! -d "$dir" ]; then
        echo "skip: $dir not found"
        return
    fi
    if [ "${UNINSTALL:-0}" = 1 ]; then
        [ -L "$dir/$name" ] && rm "$dir/$name" && echo "removed $dir/$name"
        return
    fi
    if [ -e "$dir/$name" ] && [ ! -L "$dir/$name" ]; then
        echo "skip: $dir/$name exists and is not a symlink"
        return
    fi
    ln -sfn "$src" "$dir/$name"
    echo "linked $dir/$name"
}

[ "${1:-}" = "--uninstall" ] && UNINSTALL=1
link "$HERE/comfyui/vram_orchestrator"    "$PACKAGES/ComfyUI/custom_nodes"                       vram_orchestrator
link "$HERE/invokeai/vram_orchestrator"   "$PACKAGES/InvokeAI/invokeai-root/nodes"               vram_orchestrator
link "$HERE/forge/vram-orchestrator"      "$PACKAGES/Stable Diffusion WebUI Forge - Neo/extensions" vram-orchestrator

if [ "${UNINSTALL:-0}" != 1 ]; then
    echo
    echo "Open WebUI: Admin Panel > Functions > Import, paste $HERE/openwebui/vram_orchestrator_filter.py,"
    echo "then enable it and set it to Global. It gates llama.cpp and PolyStrata requests from Open WebUI."
    echo
    # PolyStrata needs no link: the orchestrator starts it through the launcher.
    CONFIG="$HERE/../config.toml"
    if grep -q 'kind = "polystrata"' "$CONFIG" 2>/dev/null; then
        if grep -q 'plugins/polystrata/launch.py' "$CONFIG"; then
            echo "PolyStrata: started through $HERE/polystrata/launch.py (every model load is gated)."
        else
            echo "PolyStrata: NOT gated. In Settings > Services, replace serve/server.py in its command with"
            echo "  $HERE/polystrata/launch.py"
        fi
    fi
fi
