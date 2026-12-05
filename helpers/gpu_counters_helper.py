#!/usr/bin/python3 -I
"""VRAM Orchestrator's GPU counter helper: the only part of the project that runs as root.

Why root: the GPU's hardware counters (SMs active, tensor cores, DRAM bandwidth, PCIe, ...)
are restricted to administrators by the NVIDIA driver unless the system-wide setting
NVreg_RestrictProfilingToAdminUsers=0 is used. Nsight Systems samples them for the whole GPU
from its own (root) process, so the services themselves keep running as the user.

How it runs: `helpers/install_gpu_counters_helper.sh` (run with sudo) copies it to a root-owned
place, /usr/local/libexec/vram-orchestrator/gpu-counters-helper, so nothing running as the user
can change the code that pkexec later runs as root. The orchestrator starts that copy with
    pkexec /usr/local/libexec/vram-orchestrator/gpu-counters-helper --nsys <path to nsys>
(the first line runs it with `python3 -I`) and talks to it only through the pipes pkexec hands
over (no socket, no files it reads).

What it does, and nothing more:
- stdin, one word per line: "start" (begin recording), "stop" (end it), "quit".
- stdout, one JSON object per line: ready, recording, stopped (with the report's path), error, bye.
- Recording: an Nsight Systems session holding `sleep infinity` run as the user (so nothing runs
  as root but nsys itself), switched on and off with `nsys start` / `nsys stop` and
  --gpu-metrics-devices=0. Only GPU metrics are collected: no CUDA, CPU or OS tracing.
- Reports go to a fresh private directory under /tmp (root-owned, 0711) and are handed to the
  user as files they own (0644); no root process ever writes into a user-controlled path.
  nsys's own temporary files go there too (TMPDIR), not to the shared /tmp/nsys-root.
- A recording stops by itself after MAX_RECORDING seconds. Closing stdin (the orchestrator
  exiting) ends the session, deletes the directory and exits.

Checks: the user is the one pkexec authenticated (PKEXEC_UID), never an argument. nsys must be
an absolute path to a file owned by root and writable only by root, as must every directory
above it. Standard library only, and it refuses to run unless Python is in isolated mode (-I),
so no user site-packages, environment variables or current-directory files load.
"""

from __future__ import annotations

import json
import os
import pwd
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time

SESSION = "vram_orch_gpu_counters"
FREQUENCY_HZ = 1000
MAX_RECORDING = 15 * 60  # seconds
NSYS_TIMEOUT = 120  # seconds for one nsys command


def emit(event: str, **fields) -> None:
    sys.stdout.write(json.dumps({"event": event, **fields}) + "\n")
    sys.stdout.flush()


def root_only(path: str) -> None:
    """`path` and every directory above it are owned by root and writable only by root."""
    p = path
    while True:
        st = os.stat(p)
        if st.st_uid != 0 or st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise ValueError(f"{p} must be owned by root and writable only by root")
        parent = os.path.dirname(p)
        if parent == p:
            return
        p = parent


def safe_root_file(path: str) -> str:
    """The real path of `path` if it, and every directory above it, is owned and writable only by root."""
    if not os.path.isabs(path):
        raise ValueError(f"not an absolute path: {path}")
    real = os.path.realpath(path)
    root_only(real)
    if not os.path.isfile(real) or not os.access(real, os.X_OK):
        raise ValueError(f"not an executable file: {real}")
    return real


def target_user() -> pwd.struct_passwd:
    """The user pkexec authenticated."""
    uid = os.environ.get("PKEXEC_UID")
    if uid is None or not uid.isdigit():
        raise ValueError("PKEXEC_UID is not set: start this helper with pkexec")
    user = pwd.getpwuid(int(uid))
    if user.pw_uid == 0:
        raise ValueError("refusing to run the session as root")
    return user


class Helper:
    """The command loop. `run` executes an nsys command line (a list) and returns
    (exit code, output); it is replaced in tests."""

    def __init__(self, nsys: str, user: pwd.struct_passwd, workdir: str, run=None, spawn=None):
        self.nsys = nsys
        self.user = user
        self.workdir = workdir
        # nsys keeps temporary files under $TMPDIR (else the shared /tmp/nsys-root, which another
        # account could have created first): give it the private directory instead.
        self.env = {"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "TMPDIR": workdir, "HOME": "/root", "LANG": "C.UTF-8"}
        self.run = run or self._run
        self.spawn = spawn or self._spawn
        self._launcher = None
        self.recording = False
        self.count = 0
        self._timer: threading.Timer | None = None
        self._lock = threading.Lock()
        self._session = False

    def _run(self, argv: list[str]) -> tuple[int, str]:
        try:
            r = subprocess.run(argv, capture_output=True, text=True, timeout=NSYS_TIMEOUT, env=self.env)
        except (OSError, subprocess.TimeoutExpired) as e:
            return 1, str(e)
        return r.returncode, (r.stderr or r.stdout).strip()

    def _spawn(self, argv: list[str]):
        return subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, start_new_session=True, env=self.env)

    def _nsys(self, *args: str) -> tuple[int, str]:
        return self.run([self.nsys, *args])

    def open_session(self, timeout: float = 20.0) -> None:
        """Start the session around a placeholder run as the user (`nsys launch` stays in the
        foreground while it runs, so it is started in the background) and wait until it is listed."""
        holder = shutil.which("sleep", path="/usr/bin:/bin") or "/usr/bin/sleep"
        self._launcher = self.spawn([
            self.nsys, "launch", f"--session-new={SESSION}", "--trace=none",
            f"--run-as={self.user.pw_name}", "--wait=primary", holder, "infinity",
        ])
        self._session = True
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            code, out = self._nsys("sessions", "list", "--show-header=false")
            if code == 0 and SESSION in out:
                return
            if self._launcher.poll() is not None:
                raise RuntimeError(f"nsys launch exited with code {self._launcher.returncode}")
            time.sleep(0.2)
        raise RuntimeError("the nsys session did not start")

    def start(self) -> None:
        with self._lock:
            if self.recording:
                emit("error", message="already recording")
                return
            self.count += 1
            out = os.path.join(self.workdir, f"gpu-counters-{self.count}")
            code, msg = self._nsys(
                "start", f"--session={SESSION}", f"--output={out}", "--force-overwrite=true",
                "--gpu-metrics-devices=0", f"--gpu-metrics-frequency={FREQUENCY_HZ}",
                "--sample=none", "--cpuctxsw=none",
            )
            if code != 0:
                emit("error", message=f"nsys start failed: {msg.splitlines()[-1] if msg else code}")
                return
            self.recording = True
            self._timer = threading.Timer(MAX_RECORDING, self._time_limit)
            self._timer.daemon = True
            self._timer.start()
            emit("recording", since=time.monotonic())

    def _time_limit(self) -> None:
        emit("error", message=f"recording stopped after the {MAX_RECORDING // 60} min limit")
        self.stop()

    def stop(self) -> None:
        with self._lock:
            if not self.recording:
                return
            if self._timer:
                self._timer.cancel()
            self.recording = False
            code, msg = self._nsys("stop", f"--session={SESSION}")
            report = os.path.join(self.workdir, f"gpu-counters-{self.count}.nsys-rep")
            if code != 0 or not os.path.isfile(report):
                emit("error", message=f"nsys stop failed: {msg.splitlines()[-1] if msg else code}")
                return
            # Hand the file to the user, so the orchestrator can read it; earlier ones are removed.
            os.chown(report, self.user.pw_uid, self.user.pw_gid)
            os.chmod(report, 0o644)
            for name in os.listdir(self.workdir):
                path = os.path.join(self.workdir, name)
                if path != report and os.path.isfile(path):
                    os.unlink(path)
            emit("stopped", report=report, until=time.monotonic())

    def close(self) -> None:
        self.stop()
        if self._session:
            self._nsys("shutdown", f"--session={SESSION}", "--kill=sigkill")
            self._session = False
        if self._launcher is not None and self._launcher.poll() is None:
            self._launcher.kill()

    def serve(self, lines) -> None:
        for line in lines:
            command = line.strip()
            if command == "start":
                self.start()
            elif command == "stop":
                self.stop()
            elif command == "quit":
                break
            elif command:
                emit("error", message=f"unknown command: {command[:40]!r}")


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[0] != "--nsys":
        emit("error", message="usage: gpu_counters_helper.py --nsys /path/to/nsys")
        return 2
    try:
        if os.geteuid() != 0:
            raise ValueError("this helper must run as root (through pkexec)")
        if not sys.flags.isolated:
            raise ValueError("run this helper with python3 -I (its first line does; start it directly)")
        nsys = safe_root_file(argv[1])
        user = target_user()
    except (ValueError, OSError, KeyError) as e:
        emit("error", message=str(e))
        return 2
    workdir = tempfile.mkdtemp(prefix="vram-orch-gpu-")
    os.chmod(workdir, 0o711)  # the user may open the files handed to them, not list the directory
    helper = Helper(nsys, user, workdir)
    try:
        helper.open_session()
        emit("ready", user=user.pw_name, nsys=nsys, frequency=FREQUENCY_HZ)
        helper.serve(sys.stdin)
    except Exception as e:  # noqa: BLE001 - report anything to the orchestrator
        emit("error", message=str(e))
        return 1
    finally:
        helper.close()
        shutil.rmtree(workdir, ignore_errors=True)
        emit("bye")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
