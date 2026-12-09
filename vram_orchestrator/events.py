"""Tray notifications: what the orchestrator tells the user (Orchestrator.notify), the GUI shows."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum


class EventLevel(StrEnum):
    """How a notification looks: info, a green check (it went well), warning, error."""

    INFO = "info"
    SUCCESS = "success"
    WARNING = "warning"
    ERROR = "error"


# The log level each is written to the log with.
LOG_LEVEL = {EventLevel.INFO: logging.INFO, EventLevel.SUCCESS: logging.INFO,
             EventLevel.WARNING: logging.WARNING, EventLevel.ERROR: logging.ERROR}


@dataclass
class Event:
    level: EventLevel
    message: str
