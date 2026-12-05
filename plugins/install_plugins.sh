#!/bin/bash
# Installs the VRAM Orchestrator plugins into your tools.
#
#   plugins/install_plugins.sh              pick your tools, give their folders, link the plugins
#   plugins/install_plugins.sh --uninstall  remove the links made before
#
# The plugins are symlinked, so updating the orchestrator updates them; re-run after reinstalling
# a tool. Your answers are kept in plugins/.install.conf and offered again next time.
set -euo pipefail

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
APP="$(cd "$HERE/.." && pwd)"
CONF="$HERE/.install.conf"
FILTER="$HERE/openwebui/vram_orchestrator_filter.py"
SM_PACKAGES="$(readlink -m "$APP/../../sm/Data/Packages")"  # the default layout (Stability Matrix)

# The tools, in menu order. Open WebUI takes no folder: its filter is pasted into it.
TOOLS=(comfyui invokeai forge openwebui)
declare -A LABEL=(
    [comfyui]="ComfyUI"
    [invokeai]="InvokeAI"
    [forge]="Forge / Forge Neo"
    [openwebui]="Open WebUI"
)
declare -A NOTE=(
    [comfyui]="custom node, gates its model loads"
    [invokeai]="node pack, gates its model cache"
    [forge]="extension, gates its model loads"
    [openwebui]="filter, gates llama.cpp and PolyStrata requests (printed at the end)"
)
declare -A ASK=(
    [comfyui]="ComfyUI folder (the one with main.py and custom_nodes/)"
    [invokeai]="InvokeAI root folder (the one with invokeai.yaml and nodes/)"
    [forge]="Forge folder (the one with webui.py and extensions/)"
)
declare -A DEFAULT=(
    [comfyui]="$SM_PACKAGES/ComfyUI"
    [invokeai]="$SM_PACKAGES/InvokeAI/invokeai-root"
    [forge]="$SM_PACKAGES/Stable Diffusion WebUI Forge - Neo"
)
declare -A WANT=() TOOL_PATH=()

# ----- remembered answers --------------------------------------------------------------------

load_conf() {
    [ -f "$CONF" ] || return 0
    local key value
    while IFS='=' read -r key value; do
        case "$key" in
            want_*) WANT[${key#want_}]="$value" ;;
            path_*) TOOL_PATH[${key#path_}]="$value" ;;
        esac
    done < "$CONF"
}

save_conf() {
    local t
    {
        echo "# Written by install_plugins.sh: your tools and their folders."
        for t in "${TOOLS[@]}"; do
            echo "want_$t=${WANT[$t]:-0}"
            if [ -n "${TOOL_PATH[$t]:-}" ]; then echo "path_$t=${TOOL_PATH[$t]}"; fi
        done
    } > "$CONF"
}

# ----- linking -----------------------------------------------------------------------------------

# Where each plugin goes inside the folder the user gave, and what it is called there.
target_dir() {  # target_dir <tool> <folder>
    case "$1" in
        comfyui) echo "$2/custom_nodes" ;;
        invokeai) echo "$2/nodes" ;;
        forge) echo "$2/extensions" ;;
    esac
}
declare -A SOURCE=(
    [comfyui]="$HERE/comfyui/vram_orchestrator"
    [invokeai]="$HERE/invokeai/vram_orchestrator"
    [forge]="$HERE/forge/vram-orchestrator"
)
declare -A LINK_NAME=([comfyui]=vram_orchestrator [invokeai]=vram_orchestrator [forge]=vram-orchestrator)

# The folder the user meant: they may give the plugin folder itself (custom_nodes, nodes, extensions).
normalise() {  # normalise <tool> <path>
    local tool="$1" p="${2%/}"
    p="${p/#\~/$HOME}"
    case "$tool:$(basename -- "$p")" in
        comfyui:custom_nodes | invokeai:nodes | forge:extensions) p="$(dirname -- "$p")" ;;
    esac
    readlink -m -- "$p"
}

# Why a folder is not the tool's (empty: it is).
check() {  # check <tool> <folder>
    local tool="$1" dir="$2"
    [ -d "$dir" ] || { echo "no such folder"; return; }
    case "$tool" in
        comfyui) [ -d "$dir/custom_nodes" ] || echo "no custom_nodes/ in it" ;;
        invokeai) [ -d "$dir/nodes" ] || [ -f "$dir/invokeai.yaml" ] || echo "no invokeai.yaml or nodes/ in it" ;;
        forge) [ -d "$dir/extensions" ] || echo "no extensions/ in it" ;;
    esac
}

link() {  # link <tool> <folder>
    local tool="$1" dir name
    dir="$(target_dir "$tool" "$2")"
    name="${LINK_NAME[$tool]}"
    mkdir -p "$dir"  # InvokeAI creates nodes/ on its first start
    if [ -e "$dir/$name" ] && [ ! -L "$dir/$name" ]; then
        echo "  ✗ ${LABEL[$tool]}: $dir/$name exists and is not a link; left as it is"
        return
    fi
    ln -sfn "${SOURCE[$tool]}" "$dir/$name"
    echo "  ✓ ${LABEL[$tool]}: linked $dir/$name"
}

unlink_tool() {  # unlink_tool <tool> <folder>
    local tool="$1" dir name
    dir="$(target_dir "$tool" "$2")"
    name="${LINK_NAME[$tool]}"
    if [ -L "$dir/$name" ]; then
        rm "$dir/$name"
        echo "removed $dir/$name"
    fi
}

# ----- uninstall -----------------------------------------------------------------------------------

if [ "${1:-}" = "--uninstall" ]; then
    load_conf
    for t in comfyui invokeai forge; do
        unlink_tool "$t" "${TOOL_PATH[$t]:-${DEFAULT[$t]}}"
    done
    echo "Open WebUI: delete the filter in Admin Panel > Functions yourself."
    exit 0
fi
if [ -n "${1:-}" ]; then
    echo "usage: $0 [--uninstall]" >&2
    exit 2
fi
if [ ! -t 0 ] || [ ! -t 1 ]; then
    echo "Run this in a terminal: it asks which tools you have." >&2
    exit 1
fi

# ----- picking the tools -----------------------------------------------------------------------------

load_conf
if [ ! -f "$CONF" ]; then  # first run: tick what the default layout has
    for t in comfyui invokeai forge; do
        if [ -z "$(check "$t" "${DEFAULT[$t]}")" ]; then WANT[$t]=1; fi
    done
    WANT[openwebui]=1
fi

restore_terminal() { tput cnorm 2>/dev/null || true; }
trap restore_terminal EXIT
trap 'restore_terminal; echo; exit 130' INT

pick_tools() {
    local cursor=0 key rest i t mark n=${#TOOLS[@]}
    tput civis 2>/dev/null || true
    while true; do
        clear
        echo "VRAM Orchestrator: install the plugins"
        echo
        echo "Which of these tools do you have?"
        echo "  ↑/↓ move   Space tick or untick   Enter continue   q quit"
        echo
        for i in "${!TOOLS[@]}"; do
            t="${TOOLS[$i]}"
            if [ "${WANT[$t]:-0}" = 1 ]; then mark="[x]"; else mark="[ ]"; fi
            if [ "$i" = "$cursor" ]; then
                printf ' \e[7m> %s %-18s\e[0m  %s\n' "$mark" "${LABEL[$t]}" "${NOTE[$t]}"
            else
                printf '   %s %-18s  %s\n' "$mark" "${LABEL[$t]}" "${NOTE[$t]}"
            fi
        done
        echo
        echo "llama.cpp and PolyStrata need no plugin here: Open WebUI's filter gates llama.cpp,"
        echo "and the orchestrator starts PolyStrata through plugins/polystrata/launch.py."
        IFS= read -rsn1 key || exit 1
        case "$key" in
            $'\e')
                IFS= read -rsn2 -t 0.1 rest || rest=""
                case "$rest" in
                    "[A") cursor=$(( (cursor + n - 1) % n )) ;;
                    "[B") cursor=$(( (cursor + 1) % n )) ;;
                esac ;;
            " ")
                t="${TOOLS[$cursor]}"
                if [ "${WANT[$t]:-0}" = 1 ]; then WANT[$t]=0; else WANT[$t]=1; fi ;;
            k) cursor=$(( (cursor + n - 1) % n )) ;;
            j) cursor=$(( (cursor + 1) % n )) ;;
            q | Q) restore_terminal; echo; exit 0 ;;
            "") break ;;  # Enter
        esac
    done
    restore_terminal
}

ask_paths() {
    local t answer dir why
    clear
    echo "VRAM Orchestrator: install the plugins"
    echo
    echo "Where is each tool? Tab completes folder names; Enter accepts what is shown."
    echo "Leave it empty to skip that tool."
    for t in comfyui invokeai forge; do
        [ "${WANT[$t]:-0}" = 1 ] || continue
        echo
        while true; do
            read -e -r -p "${ASK[$t]}:"$'\n'"  " -i "${TOOL_PATH[$t]:-${DEFAULT[$t]}}" answer || exit 1
            if [ -z "$answer" ]; then
                echo "  skipping ${LABEL[$t]}"
                WANT[$t]=0
                break
            fi
            dir="$(normalise "$t" "$answer")"
            why="$(check "$t" "$dir")"
            if [ -z "$why" ]; then
                TOOL_PATH[$t]="$dir"
                break
            fi
            echo "  $dir: $why. Try again (or leave it empty to skip)."
        done
    done
}

pick_tools
ask_paths
save_conf

clear
echo "VRAM Orchestrator: install the plugins"
echo
linked=0
for t in comfyui invokeai forge; do
    if [ "${WANT[$t]:-0}" = 1 ]; then
        link "$t" "${TOOL_PATH[$t]}"
        linked=1
    fi
done
[ "$linked" = 1 ] || echo "  No plugins to link."
echo "  Restart a tool that is running to load its plugin."

# PolyStrata is gated by starting it through the launcher: say whether config.toml does.
CONFIG="${VRAM_ORCH_CONFIG:-$APP/config.toml}"
if grep -q 'kind = "polystrata"' "$CONFIG" 2>/dev/null; then
    echo
    if grep -q 'plugins/polystrata/launch.py' "$CONFIG"; then
        echo "  ✓ PolyStrata: started through plugins/polystrata/launch.py (every model load is gated)."
    else
        echo "  ✗ PolyStrata: NOT gated. In Settings > Services, start it through"
        echo "      $HERE/polystrata/launch.py"
    fi
fi

if [ "${WANT[openwebui]:-0}" != 1 ]; then
    echo
    echo "Done."
    exit 0
fi

# Service IDs and API port the filter has to match, if this machine's config differs from its defaults.
valves=""
if [ -x "$APP/.venv/bin/python" ] && [ -f "$CONFIG" ]; then
    valves="$("$APP/.venv/bin/python" - "$CONFIG" <<'PY' 2>/dev/null || true
import sys, tomllib
cfg = tomllib.load(open(sys.argv[1], "rb"))
ids = [s["id"] for s in cfg.get("services", []) if s.get("kind") in ("llamacpp", "polystrata")]
port = cfg.get("general", {}).get("api_port", 9555)
if ids and ",".join(ids) != "llama,polystrata":
    print(f"service = {','.join(ids)}")
if port != 9555:
    print(f"orchestrator_url = http://127.0.0.1:{port}")
PY
)"
fi

echo
echo "────────────────────────────────────────────────────────────────────────────"
echo " Open WebUI"
echo
echo " When you press Enter, the Open WebUI filter is printed to this terminal and"
echo " the installer quits. Then:"
echo
echo "   1. Copy everything that is printed."
echo "   2. In Open WebUI: Admin Panel > Functions > Create (+), paste it, and save."
echo "   3. Turn the filter on, and in its menu (…) set it to Global."
if [ -n "$valves" ]; then
    echo "   4. Open its Valves (gear icon) and set:"
    while IFS= read -r line; do echo "        $line"; done <<< "$valves"
fi
echo
echo " (The file is also at $FILTER)"
echo "────────────────────────────────────────────────────────────────────────────"
read -r -p " Press Enter to print the filter. " _ || true
clear
cat "$FILTER"
