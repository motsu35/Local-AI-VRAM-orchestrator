#!/bin/bash
# Installs the GPU counter helper where pkexec runs it as root: a root-owned copy in
# /usr/local/libexec that nothing running as your user can change (the copy in this folder is
# yours to edit, so the orchestrator never runs it as root). Also adds a polkit action, so the
# password prompt says what it is for.
#
#   sudo helpers/install_gpu_counters_helper.sh             install, or update after a new version
#   sudo helpers/install_gpu_counters_helper.sh --uninstall remove both again
set -euo pipefail

if [ "$(id -u)" != 0 ]; then
    echo "Run it with sudo: sudo $0 $*" >&2
    exit 1
fi
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
DEST_DIR=/usr/local/libexec/vram-orchestrator
DEST="$DEST_DIR/gpu-counters-helper"
POLICY=/usr/share/polkit-1/actions/org.vram-orchestrator.gpu-counters.policy

if [ "${1:-}" = "--uninstall" ]; then
    rm -f "$DEST" "$POLICY"
    rmdir "$DEST_DIR" 2>/dev/null || true
    rm -rf /tmp/vram-orch-gpu-*  # recordings it may have left
    echo "Removed $DEST and $POLICY"
    exit 0
fi

install -d -o root -g root -m 0755 "$DEST_DIR"
install -o root -g root -m 0755 "$HERE/gpu_counters_helper.py" "$DEST"
echo "Installed $DEST"

POLICY_XML='<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE policyconfig PUBLIC "-//freedesktop//DTD PolicyKit Policy Configuration 1.0//EN"
 "http://www.freedesktop.org/standards/PolicyKit/1/policyconfig.dtd">
<policyconfig>
  <vendor>VRAM Orchestrator</vendor>
  <action id="org.vram-orchestrator.gpu-counters">
    <description>Record GPU hardware counters</description>
    <message>VRAM Orchestrator wants to record the GPU hardware counters, which the NVIDIA driver lets only administrators read.</message>
    <defaults>
      <allow_any>auth_admin</allow_any>
      <allow_inactive>auth_admin</allow_inactive>
      <allow_active>auth_admin</allow_active>
    </defaults>
    <annotate key="org.freedesktop.policykit.exec.path">'"$DEST"'</annotate>
  </action>
</policyconfig>'
if printf '%s\n' "$POLICY_XML" > "$POLICY" 2>/dev/null; then
    chmod 0644 "$POLICY"
    echo "Installed $POLICY"
else
    echo "Note: could not write $POLICY (read-only /usr?); pkexec will show its generic prompt."
fi
