"""Settings → Services: the list of services, the form for the selected one, and under it the help
area: where the orchestrator listens for the service (live, from its status) and what the harder
fields mean."""

from __future__ import annotations

import copy
import html
import re

from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .config import GATE_PROXY_KINDS, KINDS, Config, Expansion, ServiceConfig, ServiceKind
from .control import Feature
from .expanded_edit import ExpandedView
from .form_tools import ERROR_COLOR, SAVED_COLOR, desktop_only, spin
from .proxy import RouteKind, format_address

KIND_LABELS = {
    ServiceKind.LLAMACPP: "llama.cpp (router mode)",
    ServiceKind.POLYSTRATA: "PolyStrata (--switch-on-request --lazy)",
    ServiceKind.COMFYUI: "ComfyUI",
    ServiceKind.INVOKEAI: "InvokeAI",
    ServiceKind.FORGE: "Forge / Forge Neo",
    ServiceKind.GENERIC: "Generic (start/stop only)",
}

# Shown in the empty field, and as its tooltip (so it can be read again once a value is in).
LISTEN_HINT = "e.g. 127.0.0.1:3000 (0.0.0.0:3000 opens it to your network) — leave empty to start/stop manually"
GATE_HINT = "e.g. 8090 (on the URL's host), or host:port such as 0.0.0.0:8090 to open it to your network"
URL_HINT = "e.g. http://127.0.0.1:8080"
URL_TIP = (
    "e.g. http://127.0.0.1:8080: where the tool answers, as its Command makes it listen.\n"
    "A tool listening on 0.0.0.0:8080 (--host 0.0.0.0) is open to your network; the URL can still say 127.0.0.1."
)
STATUS_MS = 2000
NAME_ROOM = 28  # px beside the longest service name
MOST_WIDTH = 320  # px: a name may not take more from the form
BUTTON_WIDTH = 34
HELP_MIN_HEIGHT = 40  # px: the help area gives way first when Settings is small
PENDING_COLOR = "#8a8a8a"

FIELD_HELP = {
    "command": (
        "Command",
        "The full launch command that starts your tool, with all its launch arguments. Use "
        "<tt>${VARIABLE}</tt> for paths: <tt>${VRAM_ORCH_ROOT}</tt> is the folder two above this app, "
        "<tt>${VRAM_ORCH_APP}</tt> this app's folder, and any environment variable works. The field shows "
        "them expanded; hover over it to see the command as written, click into it to edit.",
    ),
    "cwd": (
        "Working directory",
        "The folder the tool runs in. Needed when the tool finds its files or plugins by relative paths "
        "(e.g. <tt>python main.py</tt>). To see it for a tool started outside the VRAM Orchestrator, "
        "<tt>pgrep -af &lt;name&gt;</tt> lists the matching processes with their PIDs, and "
        "<tt>pwdx &lt;PID&gt;</tt> shows one's working directory.",
    ),
    "url": (
        "URL",
        "Where the tool's own API answers. The orchestrator checks there that the tool is up, asks which "
        "models are loaded and unloads them, and Open in browser opens it. It does not change where the tool "
        "listens: the Command does that (e.g. <tt>--host</tt> and <tt>--port</tt> for llama-server). Set "
        "where the tool listens in the Command, then give the same port here; for a tool listening on "
        "<tt>0.0.0.0</tt>, the URL can say <tt>127.0.0.1</tt>.",
    ),
    "gate": (
        "VRAM gate proxy",
        "The orchestrator listens on this port and passes every request on to the URL; a request that "
        "names a model first waits until there is room in VRAM for it (unloading other tools' models if "
        "needed). Point your user-facing tools (Open WebUI, SillyTavern, scripts) at the gate instead of "
        "the URL, and they need no plugin. A port alone listens on the URL's host; give host:port for "
        "another address, e.g. <tt>0.0.0.0:8090</tt> for your network.",
    ),
    "listen": (
        "Start on demand at",
        "Empty: you start and stop the tool (or Start together with the orchestrator does). Set: the "
        "orchestrator listens on this address while the tool is stopped, starts the tool on the first "
        "connection and passes the traffic on to the URL; after the idle timeout without traffic it stops "
        "the tool again. Point your tools at this address, not at the URL. The tool itself must listen on "
        "another port (in its Command and URL), best on <tt>127.0.0.1</tt>, so nothing reaches it past the "
        "orchestrator. With the gate proxy as well, the gate starts the tool too: its address is the only "
        "one your tools need.",
    ),
}


def _url(host: str, port: int, remote_host: str) -> tuple[str, str]:
    """(the address for a client, a note on who can reach it)."""
    if host in ("0.0.0.0", "::", ""):
        return f"http://{remote_host or '127.0.0.1'}:{port}", " (open to your network)"
    loopback = host == "localhost" or host.startswith("127.") or host == "::1"
    note = f" (on {remote_host} itself only)" if loopback and remote_host else ""
    return f"http://{format_address(host, port)}", note


def listener_status(svc: ServiceConfig, live: dict | None, remote_host: str = "") -> list[str]:
    """HTML lines for the top of the help area: where the orchestrator listens for `svc` (as the
    form has it), going by `live` (the service's "listeners" in the orchestrator's status; None
    when it has none, e.g. not saved yet)."""
    lines = []
    for kind, label, address in ((RouteKind.GATE, "The VRAM gate proxy", svc.gate_address),
                                 (RouteKind.ON_DEMAND, "Start on demand", svc.listen_address)):
        try:
            at = address()
        except ValueError:
            lines.append(_colored(ERROR_COLOR, f"{label}: the address is not a port or host:port."))
            continue
        if at is None:
            continue
        url, note = _url(*at, remote_host)
        running = (live or {}).get(kind)
        if not svc.enabled:
            lines.append(_colored(PENDING_COLOR, f"{label} is off while the service is disabled."))
        elif running is None or running.get("address") != format_address(*at):
            lines.append(_colored(PENDING_COLOR, f"{label} will listen on {url} once saved."))
        elif running.get("error"):
            lines.append(_colored(ERROR_COLOR, f"● {label} cannot listen on {url}: {running['error']}"))
        elif kind is RouteKind.GATE:
            lines.append(_colored(SAVED_COLOR, f"● {label} is listening on {url}{note}")
                         + f" — use this URL in your user-facing tools (OpenAI-style: <tt>{url}/v1</tt>).")
        else:
            lines.append(_colored(SAVED_COLOR, f"● Started on demand at {url}{note}")
                         + " — point your tools here; the service starts on the first connection.")
    return lines


def _colored(color: str, text: str) -> str:
    return f'<span style="color:{color}"><b>{html.escape(text)}</b></span>'


def help_html(svc: ServiceConfig, live: dict | None, remote_host: str = "") -> str:
    parts = [f"<p>{line}</p>" for line in listener_status(svc, live, remote_host)]
    keys = ["command", "cwd", "url"] + (["gate"] if svc.kind in GATE_PROXY_KINDS else []) + ["listen"]
    parts += [f"<p><b>{title}:</b> {text}</p>" for title, text in (FIELD_HELP[k] for k in keys)]
    return "".join(parts)


class ServicesTab(QWidget):
    structure_changed = Signal()  # a service added, removed or moved (the fields have their own signals)

    def __init__(self, config: Config, expand, offers, desktop: bool, orch=None, parent=None):
        """`config`: the Settings dialog's copy, edited in place. `expand(how, text)` and
        `offers(feature)` as the dialog has them; `orch` for the live status (None: tests)."""
        super().__init__(parent)
        self.config = config
        self.orch = orch
        self._current: int | None = None
        outer = QHBoxLayout(self)

        # As wide as the longest name: the form has more use for the room.
        self.side = QWidget()
        left = QVBoxLayout(self.side)
        left.setContentsMargins(0, 0, 0, 0)
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._select)
        for changed in (self.list.model().rowsInserted, self.list.model().rowsRemoved, self.list.model().dataChanged):
            changed.connect(lambda *_: self._fit_list())
        left.addWidget(self.list)
        row = QHBoxLayout()
        row.setSpacing(4)
        add = QPushButton("+")
        add.setToolTip("Add a service")
        add.setAccessibleName("Add")
        add.clicked.connect(self._add)
        remove = QPushButton("−")
        remove.setToolTip("Remove the selected service")
        remove.setAccessibleName("Remove")
        remove.clicked.connect(self._remove)
        self.up = QPushButton("↑")
        self.up.setToolTip("Move up (services appear in the tray menu in this order)")
        self.up.clicked.connect(lambda: self._move(-1))
        self.down = QPushButton("↓")
        self.down.setToolTip("Move down (services appear in the tray menu in this order)")
        self.down.clicked.connect(lambda: self._move(1))
        for b in (add, remove, self.up, self.down):
            b.setFixedWidth(BUTTON_WIDTH)
            row.addWidget(b)
        left.addLayout(row)
        outer.addWidget(self.side)

        form_w = QWidget()
        self.form = form = QFormLayout(form_w)
        self.f_enabled = QCheckBox("Enabled")
        self.f_name = QLineEdit()
        self.f_id = QLineEdit()
        self.f_id.setToolTip("Identifier plugins use to talk to the orchestrator (VRAM_ORCH_SERVICE).")
        self.f_kind = QComboBox()
        for kind in KINDS:
            self.f_kind.addItem(KIND_LABELS[kind], kind)
        self.f_command = QPlainTextEdit()
        self.f_command.setFixedHeight(70)
        self.f_cwd = QLineEdit()
        self.f_env = QPlainTextEdit()
        self.f_env.setPlaceholderText("KEY=value, one per line. $VARS and ~ are expanded.")
        self.f_env.setFixedHeight(80)
        self.f_url = QLineEdit()
        self.f_url.setPlaceholderText(URL_HINT)
        self.f_url.setToolTip(URL_TIP)
        self.f_gate = QCheckBox("Enable VRAM gate proxy")
        self.f_gate.setToolTip(
            "Requests sent to the gate's port wait for room in VRAM before they reach this service,\n"
            "so the tools you point there need no plugin. See the help below."
        )
        self.f_gate_listen = QLineEdit()
        self.f_gate_listen.setPlaceholderText(GATE_HINT)
        self.f_gate_listen.setToolTip(GATE_HINT)
        self.gate_row = QWidget()
        gate_row = QHBoxLayout(self.gate_row)
        gate_row.setContentsMargins(24, 0, 0, 0)  # indented under the checkbox
        gate_row.addWidget(QLabel("Port:"))
        gate_row.addWidget(self.f_gate_listen, 1)
        self.f_listen = QLineEdit()
        self.f_listen.setPlaceholderText(LISTEN_HINT)
        self.f_listen.setToolTip(LISTEN_HINT)
        self.f_idle = spin(0, 86400, 0, " s")
        self.f_idle.setToolTip(
            "Memory-managed services unload their models after this long without work.\n"
            "On-demand services are stopped after this long without traffic."
        )
        self.f_idle.setSpecialValueText("never")
        self.f_autostart = QCheckBox("Start together with the orchestrator")
        self.f_compositor = QCheckBox("Auto switch to integrated GPU when started")
        self.f_compositor.setToolTip(
            "While this service runs (model loaded or not), KWin composites on the integrated GPU.\n"
            "Once every service with this setting has stopped, it goes back to the discrete GPU.\n"
            "Needs \"Auto switch compositing GPU\" on the General tab."
        )
        self.f_compositor.setEnabled(offers(Feature.COMPOSITOR))
        if not desktop:
            desktop_only(self.f_compositor, "A headless orchestrator has no desktop to composite.")

        # Shown expanded while not being edited, as this orchestrator expands them.
        self.x_command = ExpandedView(self.f_command, lambda t: expand(Expansion.COMMAND, t))
        self.x_cwd = ExpandedView(self.f_cwd, lambda t: expand(Expansion.PATH, t))
        self.x_env = ExpandedView(self.f_env, lambda t: expand(Expansion.ENV, t))

        form.addRow(self.f_enabled)
        form.addRow("Name:", self.f_name)
        form.addRow("ID:", self.f_id)
        form.addRow("Type:", self.f_kind)
        form.addRow("Command:", self.f_command)
        form.addRow("Working directory:", self.f_cwd)
        form.addRow("Environment:", self.f_env)
        form.addRow("URL:", self.f_url)
        form.addRow(self.f_gate)
        form.addRow(self.gate_row)
        form.addRow("Start on demand at:", self.f_listen)
        form.addRow("Idle timeout:", self.f_idle)
        form.addRow(self.f_autostart)
        form.addRow(self.f_compositor)

        # The help area: where the orchestrator listens for this service, and the harder fields.
        self.help = QLabel()
        self.help.setWordWrap(True)
        self.help.setTextFormat(Qt.RichText)
        scroll = QScrollArea()
        scroll.setWidget(self.help)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setMinimumHeight(HELP_MIN_HEIGHT)  # Settings keeps the minimum size it had without it
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        right = QVBoxLayout()
        right.addWidget(form_w)
        right.addWidget(line)
        right.addWidget(scroll, 1)
        outer.addLayout(right, 1)

        self.f_kind.currentIndexChanged.connect(self._kind_changed)
        self.f_gate.toggled.connect(self._gate_toggled)
        self.f_gate.clicked.connect(self._gate_clicked)  # by the user (not when a service is shown)
        for edit in (self.f_url, self.f_gate_listen, self.f_listen):
            edit.textChanged.connect(self.refresh_help)
        self.f_enabled.toggled.connect(self.refresh_help)
        self.timer = QTimer(self)  # the live status, while the tab is on screen
        self.timer.timeout.connect(self.refresh_help)

        for svc in self.config.services:
            self.list.addItem(svc.name)
        if self.config.services:
            self.list.setCurrentRow(0)
        self._kind_changed()
        self._update_move_buttons()

    def showEvent(self, event) -> None:
        self._fit_list()  # the style that measures the names is the screen's now
        self.refresh_help()
        self.timer.start(STATUS_MS)
        super().showEvent(event)

    def hideEvent(self, event) -> None:
        self.timer.stop()
        super().hideEvent(event)

    # ----- the help area ----------------------------------------------------------------

    def refresh_help(self) -> None:
        svc = self.form_service()
        if svc is None:
            self.help.setText("")
            return
        live = None
        remote_host = ""
        if self.orch is not None:
            remote_host = "" if self.orch.local else self.orch.host.rsplit("@", 1)[-1]
            # The service as saved and running (a new or renamed one has no entry yet).
            entry = next((s for s in self.orch.status()["services"] if s["id"] == svc.id), None)
            live = entry.get("listeners") if entry is not None else None
        self.help.setText(help_html(svc, live, remote_host))

    def _kind_changed(self) -> None:
        gated = self.f_kind.currentData() in GATE_PROXY_KINDS
        self.form.setRowVisible(self.f_gate, gated)
        self.form.setRowVisible(self.gate_row, gated and self.f_gate.isChecked())
        self.refresh_help()

    def _gate_toggled(self, on: bool) -> None:
        self.form.setRowVisible(self.gate_row, on and self.f_kind.currentData() in GATE_PROXY_KINDS)
        self.refresh_help()

    def _gate_clicked(self, on: bool) -> None:
        if on and not self.f_gate_listen.text().strip():
            self.f_gate_listen.setFocus()  # ticked: the port is what it needs next

    # ----- the list ---------------------------------------------------------------------

    def _fit_list(self) -> None:
        """The longest name and some room beside it, the buttons below at least; a name past MOST_WIDTH
        is cut off, with the whole of it in its tooltip."""
        for item in (self.list.item(i) for i in range(self.list.count())):
            if item.toolTip() != item.text():  # setting it is a change, which leads here again
                item.setToolTip(item.text())
        names = max(self.list.sizeHintForColumn(0), 0) + NAME_ROOM + 2 * self.list.frameWidth()
        names += self.list.verticalScrollBar().sizeHint().width() if self.list.verticalScrollBar().isVisible() else 0
        buttons = 4 * BUTTON_WIDTH + 3 * 4
        self.side.setFixedWidth(max(buttons, min(names, MOST_WIDTH)))

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.FontChange:
            self._fit_list()

    def _update_move_buttons(self) -> None:
        row = self.list.currentRow()
        self.up.setEnabled(row > 0)
        self.down.setEnabled(0 <= row < self.list.count() - 1)

    def _move(self, delta: int) -> None:
        """Swap the selected service with its neighbour; the tray menu follows this order."""
        row = self.list.currentRow()
        new = row + delta
        if row < 0 or not 0 <= new < len(self.config.services):
            return
        if not self.store_current():
            return
        services = self.config.services
        services[row], services[new] = services[new], services[row]
        self.list.blockSignals(True)
        self.list.insertItem(new, self.list.takeItem(row))
        self.list.setCurrentRow(new)
        self.list.blockSignals(False)
        self._current = new  # the form still shows the same service, now at its new row
        self._update_move_buttons()
        self.structure_changed.emit()

    def _add(self) -> None:
        if not self.store_current():
            return
        n = len(self.config.services) + 1
        self.config.services.append(ServiceConfig(id=f"service{n}", name=f"New service {n}"))
        self.list.addItem(f"New service {n}")
        self.list.setCurrentRow(len(self.config.services) - 1)
        self.structure_changed.emit()

    def _remove(self) -> None:
        row = self.list.currentRow()
        if row < 0:
            return
        self._current = None
        del self.config.services[row]
        self.list.takeItem(row)
        self._update_move_buttons()
        self.structure_changed.emit()

    # ----- the form ---------------------------------------------------------------------

    def _read_form(self, svc: ServiceConfig) -> None:
        """Put what the form shows into `svc` (no checks)."""
        sid = self.f_id.text().strip()
        svc.enabled = self.f_enabled.isChecked()
        svc.name = self.f_name.text().strip() or sid
        svc.id = sid
        svc.kind = self.f_kind.currentData()
        svc.command = " ".join(line.strip() for line in self.x_command.raw().splitlines() if line.strip())
        svc.cwd = self.x_cwd.raw().strip()
        svc.env = _parse_env(self.x_env.raw())
        svc.url = self.f_url.text().strip()
        svc.gate_proxy = self.f_gate.isChecked()
        svc.gate_listen = self.f_gate_listen.text().strip()
        svc.listen = self.f_listen.text().strip()
        svc.idle_timeout = self.f_idle.value()
        svc.autostart = self.f_autostart.isChecked()
        svc.switch_compositor = self.f_compositor.isChecked()

    def _has_form(self) -> bool:
        return self._current is not None and self._current < len(self.config.services)

    def form_service(self) -> ServiceConfig | None:
        """The selected service as the form has it now (not stored, not checked)."""
        if not self._has_form():
            return None
        svc = copy.deepcopy(self.config.services[self._current])
        self._read_form(svc)
        return svc

    def form_into(self, config: Config) -> None:
        """Put the form into the same service of `config` (a copy of this tab's config), unchecked:
        to compare what Settings shows with what was saved."""
        if self._has_form():
            self._read_form(config.services[self._current])

    def _problem(self, svc: ServiceConfig) -> tuple[str, str] | None:
        """(title, message) when the form cannot be stored as it is."""
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", svc.id):
            return "Invalid ID", "Service IDs use lowercase letters, digits, '-' and '_'."
        listen_port = None
        if svc.listen:
            try:
                listen_port = svc.listen_address()[1]
            except ValueError:
                return "Invalid address", "On-demand address must look like host:port."
            if listen_port == svc.port():
                return "Port clash", "The on-demand port must differ from the service's own port in URL."
        if svc.gate_proxy and svc.kind in GATE_PROXY_KINDS:
            if not svc.gate_listen:
                return "VRAM gate proxy", "Give the gate proxy a port (e.g. 8090), or turn it off."
            try:
                gate_port = svc.gate_address()[1]
            except ValueError:
                return "VRAM gate proxy", "The gate proxy's address must be a port, or host:port."
            if svc.port() is None:
                return "VRAM gate proxy", "The gate proxy passes requests on to the URL: give the URL with its port."
            if gate_port in (svc.port(), listen_port):
                return "Port clash", ("The gate proxy's port must differ from the service's own port in URL "
                                      "and from its on-demand port.")
        return None

    def store_current(self) -> bool:
        """Check the form and store it into the config; False (and said) when it cannot be."""
        if not self._has_form():
            return True
        svc = self.form_service()
        if problem := self._problem(svc):
            QMessageBox.warning(self, *problem)
            return False
        self._read_form(self.config.services[self._current])
        self.list.item(self._current).setText(svc.name)
        return True

    def _select(self, row: int) -> None:
        self._update_move_buttons()
        if row == self._current:
            return
        if not self.store_current():
            self.list.blockSignals(True)
            self.list.setCurrentRow(self._current)
            self.list.blockSignals(False)
            return
        self._current = row
        if row < 0:
            return
        svc = self.config.services[row]
        self.f_enabled.setChecked(svc.enabled)
        self.f_name.setText(svc.name)
        self.f_id.setText(svc.id)
        self.f_kind.setCurrentIndex(max(0, self.f_kind.findData(svc.kind)))
        self.x_command.set_raw(svc.command)
        self.x_cwd.set_raw(svc.cwd)
        self.x_env.set_raw("\n".join(f"{k}={v}" for k, v in svc.env.items()))
        self.f_url.setText(svc.url)
        self.f_gate.setChecked(svc.gate_proxy)
        self.f_gate_listen.setText(svc.gate_listen)
        self.f_listen.setText(svc.listen)
        self.f_idle.setValue(svc.idle_timeout)
        self.f_autostart.setChecked(svc.autostart)
        self.f_compositor.setChecked(svc.switch_compositor)
        self._kind_changed()


def _parse_env(text: str) -> dict[str, str]:
    env = {}
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip()
    return env
