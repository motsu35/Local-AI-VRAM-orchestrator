#!/bin/bash
# Install the headless VRAM Orchestrator as a systemd user service on this machine (e.g. a VM),
# so it runs without a desktop and a GUI elsewhere can connect with:
#     run_orchestrator.sh --remote you@this-machine
#
#   helpers/install_headless_service.sh            install, enable and start it
#   helpers/install_headless_service.sh --remove   stop, disable and remove it
set -euo pipefail

APP_DIR="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
UNIT="$UNIT_DIR/vram-orchestrator.service"

if [[ "${1:-}" == "--remove" ]]; then
    systemctl --user disable --now vram-orchestrator.service 2>/dev/null || true
    rm -f "$UNIT"
    systemctl --user daemon-reload
    echo "Removed $UNIT"
    exit 0
fi

if [[ ! -x "$APP_DIR/.venv/bin/python" ]]; then
    echo "No virtualenv in $APP_DIR/.venv: install the orchestrator first (see README)." >&2
    exit 1
fi

mkdir -p "$UNIT_DIR"
# '|' as the sed delimiter: paths contain '/'. Escape '&' and '|' in the values.
esc() { printf '%s' "$1" | sed -e 's/[&|\\]/\\&/g'; }
sed -e "s|@APP_DIR@|$(esc "$APP_DIR")|g" -e "s|@PATH@|$(esc "$PATH")|g" \
    "$APP_DIR/helpers/vram-orchestrator.service" > "$UNIT"
systemctl --user daemon-reload
systemctl --user enable --now vram-orchestrator.service
echo "Installed and started $UNIT"

# Without lingering, user services stop when you log out (and do not start at boot).
if [[ "$(loginctl show-user "$USER" --property=Linger --value 2>/dev/null)" != "yes" ]]; then
    if loginctl enable-linger "$USER" 2>/dev/null; then
        echo "Enabled lingering: it starts at boot and keeps running after you log out."
    else
        echo "To keep it running after you log out (and start it at boot), run:"
        echo "    sudo loginctl enable-linger $USER"
    fi
fi
echo "Logs: journalctl --user -u vram-orchestrator -f   (and $APP_DIR/state/orchestrator.log)"
