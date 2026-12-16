"""Calls to the orchestrator from a widget, made on a thread, so that the window never waits for a disk
or a network. The thread holds the call and plain data only (see background.py); its outcome is handed
to the widget here, on the GUI's thread."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QObject, QTimer

from .background import background

log = logging.getLogger(__name__)

CHECK_MS = 40


class _Outcome:
    """What the thread leaves for the timer to find."""

    def __init__(self):
        self.value = None
        self.error = ""
        self.finished = False


@dataclass
class _Pending:
    outcome: _Outcome
    done: Callable[[object], None]
    failed: Callable[[str], None]


def _run(outcome: _Outcome, fn: Callable, args: tuple) -> None:
    try:
        outcome.value = fn(*args)
    except Exception as e:  # noqa: BLE001 - shown by the widget
        log.debug("A call from the GUI failed", exc_info=True)
        outcome.error = str(e) or type(e).__name__
    finally:
        outcome.finished = True


class Calls(QObject):
    """One call at a time per `what` ("overview", "report"): a newer one takes the place of one still
    running, whose outcome is dropped."""

    def __init__(self, parent: QObject):
        super().__init__(parent)
        self._pending: dict[str, _Pending] = {}
        self._timer = QTimer(self)
        self._timer.setInterval(CHECK_MS)
        self._timer.timeout.connect(self._check)

    def start(self, what: str, fn: Callable, *args, done: Callable[[object], None] = lambda value: None,
              failed: Callable[[str], None] = lambda error: None) -> None:
        """`fn`: a call of the orchestrator's; never a widget's method (the thread would hold it)."""
        outcome = _Outcome()
        self._pending[what] = _Pending(outcome, done, failed)
        background(_run, outcome, fn, args, name=f"gui-{what}")
        self._timer.start()

    def busy(self, what: str | None = None) -> bool:
        """`what` (or any call) is still running."""
        return bool(self._pending) if what is None else what in self._pending

    def _check(self) -> None:
        for what, pending in list(self._pending.items()):
            if not pending.outcome.finished or self._pending.get(what) is not pending:
                continue
            del self._pending[what]
            if pending.outcome.error:
                pending.failed(pending.outcome.error)
            else:
                pending.done(pending.outcome.value)
        if not self._pending:
            self._timer.stop()
