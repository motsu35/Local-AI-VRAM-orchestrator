# Logs

![Logs](images/logs.png)

**Settings → Logs** has every log in one place: the orchestrator's own and each service's on the
left, and **All logs** at the bottom, every log merged by time with the service's name in front of
each line. The view follows the logs while the tab is open, reading only what is new (also for a
[headless](HEADLESS.md) orchestrator on another machine).

- **Consolidated logs** (the default) keep what matters from a tool's console output: when it
  started and stopped (and its exit code), its "listening on …" lines, errors with their whole
  traceback, and whether its model loads are gated (logged once, and again only when that changes,
  for example when the orchestrator was unreachable or a model loaded without asking).
- **Raw logs** shows a single tool's whole console output instead, as the tool wrote it.
- **Hide repeated lines** (on by default) shows a line that repeats the one above it (apart from its
  time) once, followed by how many times it came again.
- The **Show** checkboxes under the log show or hide each level: debug, info, warning, error,
  critical. The level comes from the tool's own words (`INFO`, `[WARNING]`, loguru's `WARNI`,
  llama.cpp's `W` / `E`, Python errors and warnings), and a traceback's lines keep its error's level.
  Warnings are orange, errors red.
- **Clear log** (right of the checkboxes) empties the service's log files, the consolidated log and
  the console output both. The files are emptied, never removed: a running tool writes its next
  line into the empty file. With **All logs** it reads **Clear all logs**, empties every service's
  logs and the orchestrator's own, and asks first.

## Show log

**Show log** in a service's tray menu opens Settings on the Logs tab, showing that service's log.
To open logs in another program instead, pick it under **Settings → General → Log viewer**: a text
editor found on this desktop (any application that opens plain text), or **Custom** and the
program's path or command (the log file is added at the end). With a headless orchestrator, the
program gets a copy of the log.

## On disk

| File | What |
|---|---|
| `state/logs/<service>.log` | The consolidated log |
| `state/logs/raw/<service>.out` | The whole console output; emptied each time the service starts and once it passes 16 MB |
| `state/orchestrator.log` | The orchestrator's own log (rotated at 2 MB) |

**Write the full console output of services to their logs** (General tab) writes every line to the
consolidated log as well, for debugging.
