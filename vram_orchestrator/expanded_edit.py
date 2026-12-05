"""A text field that shows its value expanded (~, ${VRAM_ORCH_ROOT}, $VARIABLES) while it is not
being edited, and the value as written once clicked into: Settings → Services, for the command,
working directory and environment.

ExpandedView attaches to a QLineEdit or QPlainTextEdit. The value as written is the field's one
value: read and set it with raw() and set_raw(), never through the field's own text, which shows
the expansion while the field has no focus. The expansion comes from `expander` (the
orchestrator's, over the control API, so a remote one expands with its own variables).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from html import escape

from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import QLineEdit, QPlainTextEdit

log = logging.getLogger(__name__)

HINT = "Shown expanded, as the orchestrator uses it. Click to edit it as written:<br><tt>{raw}</tt>"


class ExpandedView(QObject):
    def __init__(self, field: QLineEdit | QPlainTextEdit, expander: Callable[[str], str]):
        super().__init__(field)
        self.field = field
        self.expander = expander
        self._raw = self._text()
        self._showing_expanded = False
        # The field's own tooltip, as rich text so it can sit above the hint.
        own = field.toolTip()
        self._tooltip = own if "<" in own else escape(own).replace("\n", "<br>")
        field.installEventFilter(self)

    # ----- the value -------------------------------------------------------------------------

    def raw(self) -> str:
        """The value as written (with its variables)."""
        return self._raw if self._showing_expanded else self._text()

    def set_raw(self, text: str) -> None:
        self._raw = text
        if self.field.hasFocus():
            self._show(text, expanded=False)
        else:
            self._show_expanded()

    # ----- showing it ------------------------------------------------------------------------

    def eventFilter(self, obj, event) -> bool:
        if obj is self.field:
            if event.type() == QEvent.FocusIn and self._showing_expanded:
                self._show(self._raw, expanded=False)
            elif event.type() == QEvent.FocusOut and not self._showing_expanded:
                self._raw = self._text()
                self._show_expanded()
        return False

    def _show_expanded(self) -> None:
        try:
            shown = self.expander(self._raw)
        except Exception as e:  # noqa: BLE001 - a lost connection: show it as written
            log.warning("Could not expand %r: %s", self._raw, e)
            shown = self._raw
        if shown == self._raw:
            self._show(self._raw, expanded=False)
        else:
            self._show(shown, expanded=True)

    def _show(self, text: str, expanded: bool) -> None:
        if text != self._text():
            if isinstance(self.field, QLineEdit):
                self.field.setText(text)
            else:
                self.field.setPlainText(text)
        self._showing_expanded = expanded
        font = self.field.font()
        font.setItalic(expanded)
        self.field.setFont(font)
        tip = HINT.format(raw=escape(self._raw).replace("\n", "<br>")) if expanded else ""
        self.field.setToolTip("<br><br>".join(t for t in (self._tooltip, tip) if t))

    def _text(self) -> str:
        return self.field.text() if isinstance(self.field, QLineEdit) else self.field.toPlainText()
