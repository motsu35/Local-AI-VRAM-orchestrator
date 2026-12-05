"""Settings → Services shows the command, working directory and environment expanded (as the
orchestrator expands them) while they are not being edited, and as written once clicked into."""

import os
import shlex

import pytest
import shiboken6
from PySide6.QtCore import QEvent
from PySide6.QtGui import QFocusEvent
from PySide6.QtWidgets import QApplication

from tests.fakes import fake_view
from vram_orchestrator.config import Config, Expansion, ServiceConfig, expand_text

HOME = os.path.expanduser("~")


def test_expansion_follows_how_a_service_is_started(monkeypatch):
    monkeypatch.setenv("VRAM_ORCH_ROOT", "/srv/ai")
    command = '${VRAM_ORCH_ROOT}/llama-server --models-dir ~/models\n  --alias "~/a b" --port 8081'
    shown = expand_text(command, Expansion.COMMAND)
    assert shown == f'/srv/ai/llama-server --models-dir {HOME}/models\n  --alias "{HOME}/a b" --port 8081'
    svc = ServiceConfig("x", "x", command=command.replace("\n", " "), cwd="~/w", env={"A": "$VRAM_ORCH_ROOT/a"})
    assert shlex.split(shown) == svc.argv()  # what is shown is what runs
    assert expand_text("~/w", Expansion.PATH) == svc.workdir()
    assert expand_text("A = $VRAM_ORCH_ROOT/a\n# B=$HOME", Expansion.ENV) == "A = /srv/ai/a\n# B=$HOME"


def focus(field, on: bool) -> None:
    QApplication.sendEvent(field, QFocusEvent(QEvent.FocusIn if on else QEvent.FocusOut))


@pytest.fixture
def dialog(qapp, monkeypatch):
    from vram_orchestrator.settings_dialog import SettingsDialog

    monkeypatch.setenv("VRAM_ORCH_ROOT", "/srv/ai")
    svc = ServiceConfig("l", "Llama", "generic", "${VRAM_ORCH_ROOT}/llama-server --port 8081", cwd="~/work",
                        env={"MODELS": "$VRAM_ORCH_ROOT/models", "PLAIN": "1"})
    plain = ServiceConfig("p", "Plain", "generic", "python main.py")
    d = SettingsDialog(Config(services=[svc, plain]))
    yield d
    d.reject()
    shiboken6.delete(d)


def test_fields_show_the_expansion_until_clicked(dialog):
    d = dialog
    assert d.f_command.toPlainText() == "/srv/ai/llama-server --port 8081" and d.f_command.font().italic()
    assert d.f_cwd.text() == f"{HOME}/work"
    assert d.f_env.toPlainText() == "MODELS=/srv/ai/models\nPLAIN=1"
    assert "${VRAM_ORCH_ROOT}/llama-server" in d.f_command.toolTip()
    assert d.x_command.raw() == "${VRAM_ORCH_ROOT}/llama-server --port 8081"  # what is saved

    focus(d.f_command, True)  # clicked into: as written, to edit
    assert d.f_command.toPlainText() == "${VRAM_ORCH_ROOT}/llama-server --port 8081"
    assert not d.f_command.font().italic()
    d.f_command.setPlainText("${VRAM_ORCH_ROOT}/llama-server --port 9000")
    focus(d.f_command, False)
    assert d.f_command.toPlainText() == "/srv/ai/llama-server --port 9000"

    d.list.setCurrentRow(1)  # stored as written, then another service
    assert d.config.services[0].command == "${VRAM_ORCH_ROOT}/llama-server --port 9000"
    assert d.config.services[0].cwd == "~/work" and d.config.services[0].env["MODELS"] == "$VRAM_ORCH_ROOT/models"
    assert d.f_command.toPlainText() == "python main.py" and not d.f_command.font().italic()  # nothing to expand
    d.list.setCurrentRow(0)
    assert d.f_cwd.text() == f"{HOME}/work"


def test_the_orchestrator_expands_not_this_machine(qapp):
    """A remote orchestrator's variables are its own: the dialog asks it."""
    from vram_orchestrator.settings_dialog import SettingsDialog

    asked = []
    orch = fake_view(expand_texts=lambda items: asked.extend(items) or [f"<vm>{t}" for _how, t in items])
    cfg = Config(services=[ServiceConfig("l", "L", "generic", "$HOME/x", cwd="~/w")])
    orch.config = cfg
    d = SettingsDialog(cfg, orch)
    try:
        assert d.f_command.toPlainText() == "<vm>$HOME/x" and d.f_cwd.text() == "<vm>~/w"
        assert [Expansion.COMMAND, "$HOME/x"] in asked
    finally:
        d.reject()
        shiboken6.delete(d)


def test_expansion_over_the_control_api():
    from vram_orchestrator.client import InProcess
    from vram_orchestrator.control import ControlService, RpcError

    t = InProcess(ControlService(fake_view()))
    assert t.call("expand_texts", [["path", "~/w"], ["env", "A=~/a"]]) == [f"{HOME}/w", f"A={HOME}/a"]
    with pytest.raises(RpcError, match="bad request"):
        t.call("expand_texts", [["nope", "x"]])
