"""The one way this program starts a thread.

background(fn, *args, name=...) runs fn on a daemon thread with a name (it shows in logs and
tracebacks), started at once. An exception is logged with its traceback and the thread's name, and
handed to `on_error` when the caller says how to tell the user (a tray notification); otherwise it
would only reach stderr.

Never pass a Qt widget's method or anything holding a widget: the thread would keep the widget
alive past its dialog, and Qt objects may only be touched from the GUI thread. Pass plain data
and objects, and let the widget poll the outcome.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

log = logging.getLogger(__name__)


def background(fn: Callable, *args, name: str, on_error: Callable[[Exception], None] | None = None) -> threading.Thread:
    def run() -> None:
        try:
            fn(*args)
        except Exception as e:  # noqa: BLE001 - logged here, reported by on_error
            log.exception("Background task %s failed", name)
            if on_error is not None:
                try:
                    on_error(e)
                except Exception:  # noqa: BLE001
                    log.exception("Reporting the failure of %s failed", name)

    thread = threading.Thread(target=run, name=name, daemon=True)
    thread.start()
    return thread
