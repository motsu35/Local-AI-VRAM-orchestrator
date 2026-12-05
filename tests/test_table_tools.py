"""Read-only cell viewer and copying for tables (vram_orchestrator.table_tools)."""

import json
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def app():
    from PySide6.QtWidgets import QApplication

    from tests.test_timeline import _APP

    if not _APP:
        _APP.append(QApplication.instance() or QApplication([]))
    return _APP


def make_table(app):
    from PySide6.QtWidgets import QTreeWidget, QTreeWidgetItem

    from vram_orchestrator.table_tools import inspectable

    tree = inspectable(QTreeWidget())
    app.append(tree)
    tree.setHeaderLabels(["Name", "Command"])
    long = "/usr/bin/python main.py --listen 0.0.0.0 --port 8188 --preview-method auto " * 3
    item = QTreeWidgetItem(tree, ["comfyui", long])
    tree.resize(400, 200)
    tree.show()
    return tree, item, long


def test_double_click_opens_a_read_only_viewer(app):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from vram_orchestrator.table_tools import inspecting

    tree, item, long = make_table(app)
    tree.itemDoubleClicked.emit(item, 1)
    viewer = tree._cell_viewer
    assert inspecting(tree)
    assert viewer.text() == long and viewer.isReadOnly()
    assert viewer.selectedText() == long  # ready to copy
    QTest.keyClick(viewer, Qt.Key_End)  # the cursor moves through text that does not fit
    assert viewer.cursorPosition() == len(long)
    QTest.keyClick(viewer, Qt.Key_A)  # typing changes nothing
    assert viewer.text() == long
    QTest.keyClick(viewer, Qt.Key_Escape)
    assert not inspecting(tree)
    tree.hide()


def test_viewer_closes_when_the_table_is_rebuilt(app):
    from vram_orchestrator.table_tools import inspecting, open_cell

    tree, item, _ = make_table(app)
    open_cell(tree, item, 0)
    assert inspecting(tree)
    tree.clear()
    assert not inspecting(tree)
    tree.hide()


def test_copy_row_as_json(app):
    from PySide6.QtWidgets import QTreeWidgetItem

    from vram_orchestrator.table_tools import row_json

    tree, item, long = make_table(app)
    assert json.loads(row_json(tree, item)) == {"Name": "comfyui", "Command": long}
    group = QTreeWidgetItem(tree, ["Kernels (2)"])
    group.setFirstColumnSpanned(True)
    assert json.loads(row_json(tree, group)) == {"Name": "Kernels (2)"}
    tree.hide()


def test_refresh_waits_while_a_cell_is_open(app):
    """Performance → Now is rebuilt every second; it must not pull the cell from under the viewer."""
    from types import SimpleNamespace

    from vram_orchestrator.perf_tab import RequestsView
    from vram_orchestrator.table_tools import close_cell, inspecting, open_cell

    def status():
        return {"services": [{"id": "svc", "name": "ComfyUI", "kind": "comfyui", "running": True, "loaded": True,
                              "busy": False, "usage": 2 * 1024**3, "detail": {}}]}

    orch = SimpleNamespace(status=status, proc_status={}, rss=lambda pids: 0,
                           perf=SimpleNamespace(calls=lambda: [], current_model=lambda sid: "SDXL", context=lambda s: (None, None)))
    view = RequestsView(orch, lambda: False)
    app.append(view)
    view.refresh()
    item = view.now.topLevelItem(0)
    open_cell(view.now, item, 1)
    view.refresh()
    assert inspecting(view.now) and view.now.topLevelItem(0) is item
    close_cell(view.now)
    view.refresh()
    assert view.now.topLevelItem(0) is not item  # rebuilt again once closed
