#!/bin/bash
# Launches the VRAM Orchestrator tray app (also used by the start-menu entry).
cd "$(dirname "$(readlink -f "$0")")" || exit 1
exec .venv/bin/python -m vram_orchestrator "$@"
