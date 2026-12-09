"""Settings tab listing every process that holds GPU memory, task-manager style."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .table_tools import inspectable, inspecting

MiB = 1024**2
GB = 1024**3
REFRESH_MS = 2000
# Ending one of these takes the desktop session (or part of it) down with it.
SESSION_PROCESSES = {"kwin_wayland", "kwin_x11", "Xwayland", "Xorg", "plasmashell", "gnome-shell", "sddm-greeter"}

COLUMNS = ("Name", "PID", "Service", "User", "Type", "VRAM", "Command")
NAME, PID, SERVICE, USER, TYPE, VRAM, COMMAND = range(len(COLUMNS))


class _Row(QTreeWidgetItem):
    """Sorts numeric columns by value instead of by text."""

    def __lt__(self, other: QTreeWidgetItem) -> bool:
        col = self.treeWidget().sortColumn() if self.treeWidget() else 0
        a, b = self.data(col, Qt.UserRole), other.data(col, Qt.UserRole)
        if a is not None and b is not None:
            return a < b
        return self.text(col).lower() < other.text(col).lower()


STOP_HINT = ("Stopping a service sends SIGTERM to its process group; nothing is force-killed unless you "
             "choose Force stop.")


class GpuProcessesTab(QWidget):
    def __init__(self, orch, parent=None):
        super().__init__(parent)
        self.orch = orch
        self._items: dict[int, _Row] = {}

        self.usage = QProgressBar()
        self.usage.setTextVisible(True)
        self.summary = QLabel()
        self.summary.setWordWrap(True)

        self.table = QTreeWidget()
        self.table.setHeaderLabels(COLUMNS)
        self.table.setRootIsDecorated(False)
        self.table.setAlternatingRowColors(True)
        self.table.setUniformRowHeights(True)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(VRAM, Qt.DescendingOrder)
        header = self.table.header()
        header.setStretchLastSection(True)
        for col in (NAME, PID, SERVICE, USER, TYPE, VRAM):
            header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self.table.headerItem().setTextAlignment(VRAM, Qt.AlignRight | Qt.AlignVCenter)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        inspectable(self.table)

        self.kill_nice = QPushButton("Kill (nice)")
        self.kill_nice.setToolTip("Ask the process to exit (SIGTERM). Services started by the orchestrator are stopped normally.")
        self.kill_nice.clicked.connect(lambda: self._kill(force=False))
        self.kill_force = QPushButton("Kill (force)")
        self.kill_force.setToolTip("End the process immediately (SIGKILL). Unsaved work in it is lost.")
        self.kill_force.clicked.connect(lambda: self._kill(force=True))

        # How stopping works, above the totals.
        self.stop_hint = QLabel(STOP_HINT)
        self.stop_hint.setWordWrap(True)
        notes = QVBoxLayout()
        notes.addWidget(self.stop_hint)
        notes.addWidget(self.summary)
        buttons = QHBoxLayout()
        buttons.addLayout(notes, 1)
        buttons.addWidget(self.kill_nice)
        buttons.addWidget(self.kill_force)

        layout = QVBoxLayout(self)
        layout.addWidget(self.usage)
        layout.addWidget(self.table, 1)
        layout.addLayout(buttons)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self._selection_changed()

    # Only poll while the tab is on screen.
    def showEvent(self, event) -> None:
        self.refresh()
        self.timer.start(REFRESH_MS)
        super().showEvent(event)

    def hideEvent(self, event) -> None:
        self.timer.stop()
        super().hideEvent(event)

    # ----- data -------------------------------------------------------------------------

    def _service_of(self) -> dict[int, tuple[str, str]]:
        """PID -> (service id, service name) for processes in a managed service's tree."""
        names = {s.id: s.name for s in self.orch.service_configs()}
        owners = {}
        for sid, st in list(self.orch.proc_status.items()):
            for pid in st.pids:
                owners[pid] = (sid, names.get(sid, sid))
        return owners

    def refresh(self) -> None:
        snap = self.orch.gpu.snapshot()
        if not snap.available:
            self.usage.setRange(0, 1)
            self.usage.setValue(0)
            self.usage.setFormat("GPU monitoring unavailable (NVML not found)")
            return
        self.usage.setRange(0, max(1, snap.total // MiB))
        self.usage.setValue(snap.used // MiB)
        self.usage.setFormat(f"{self.orch.gpu.name}: {snap.used / GB:.1f} / {snap.total / GB:.1f} GB used")

        if inspecting(self.table):
            return  # a cell is open for reading: rows would change and re-sort under it
        owners = self._service_of()
        pids = set(snap.kinds) | set(snap.per_pid)
        self.table.setSortingEnabled(False)
        for pid in list(self._items):
            if pid not in pids:
                self.table.takeTopLevelItem(self.table.indexOfTopLevelItem(self._items.pop(pid)))
        for pid in pids:
            item = self._items.get(pid)
            if item is None:
                item = self._items[pid] = _Row(self.table)
                name, user, cmd = self.orch.process_info(pid)
                item.setText(NAME, name)
                item.setText(PID, str(pid))
                item.setData(PID, Qt.UserRole, pid)
                item.setText(USER, user)
                item.setText(COMMAND, cmd)
                item.setToolTip(COMMAND, cmd)
                item.setTextAlignment(VRAM, Qt.AlignRight | Qt.AlignVCenter)
            used = snap.per_pid.get(pid, 0)
            item.setText(VRAM, f"{used / MiB:,.0f} MiB" if used else "—")
            item.setData(VRAM, Qt.UserRole, used)
            item.setText(TYPE, snap.kinds.get(pid, "compute"))
            item.setText(SERVICE, owners.get(pid, ("", ""))[1])
        self.table.setSortingEnabled(True)

        attributed = sum(snap.per_pid.values())
        other = max(0, snap.used - attributed)
        self.summary.setText(
            f"{len(pids)} processes · {attributed / GB:.1f} GB by processes · "
            f"{other / GB:.1f} GB driver/other"
        )
        self._selection_changed()

    # ----- actions ----------------------------------------------------------------------

    def _selected_pid(self) -> int | None:
        items = self.table.selectedItems()
        return items[0].data(PID, Qt.UserRole) if items else None

    def _selection_changed(self) -> None:
        pid = self._selected_pid()
        self.kill_nice.setEnabled(pid is not None)
        self.kill_force.setEnabled(pid is not None)

    def _kill(self, force: bool) -> None:
        pid = self._selected_pid()
        if pid is None:
            return
        item = self._items[pid]
        name = item.text(NAME)
        owner = self._service_of().get(pid)
        how = "force kill (SIGKILL)" if force else "ask to exit (SIGTERM)"

        if owner:
            text = f"{name} (PID {pid}) belongs to {owner[1]}.\n\n{'Force-stop' if force else 'Stop'} {owner[1]}?"
        else:
            text = f"{how[0].upper()}{how[1:]} {name} (PID {pid})?"
        if name in SESSION_PROCESSES:
            text += "\n\nThis process is part of your desktop session; ending it may log you out."
        if force:
            text += "\n\nUnsaved work in it will be lost."
        answer = QMessageBox.question(self, "End process", text, QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)
        if answer != QMessageBox.Yes:
            return

        try:
            if owner:
                # Through the orchestrator, so a normal stop is not reported as a crash.
                (self.orch.kill_service if force else self.orch.stop_service)(owner[0])
            else:
                self.orch.kill_pid(pid, force)
        except ProcessLookupError:
            pass
        except PermissionError:
            QMessageBox.warning(self, "End process", f"Not allowed to end {name} (PID {pid}); it belongs to another user.")
            return
        QTimer.singleShot(500, self, self.refresh)  # with self as context: dropped if the dialog is closed first
