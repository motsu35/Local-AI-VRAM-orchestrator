import os
from pathlib import Path

import pytest

from vram_orchestrator import completion as C

FIXTURES = Path(__file__).parent / "fixtures"


def entries(parse, name):
    """Entries from a saved --help output (parsed as the real binary's would be)."""
    text = (FIXTURES / name).read_text()
    C._help_text.cache_clear()
    orig = C.help_text
    C.help_text = lambda _b: text
    try:
        return {e.name: e for e in parse("x")}
    finally:
        C.help_text = orig


def test_llama_server_help():
    e = entries(C.llama_entries, "llama-server-help.txt")
    assert len(e) > 250
    for key in ("ctx-size", "cache-type-k", "flash-attn", "n-gpu-layers", "spec-type", "load-mode", "fit", "threads"):
        assert key in e, key
    assert "-c" not in e and "c" not in e  # short aliases are not preset keys
    assert e["ctx-size"].description.startswith("N  size of the prompt context")
    assert {"f16", "q8_0", "q4_0"} <= set(e["cache-type-k"].values)
    assert e["flash-attn"].values == ("on", "off", "auto")
    assert "ngram-mod" in e["spec-type"].values
    assert "(env:" not in e["threads"].description
    assert all(x.suffix == " = " for x in e.values())


def test_engine_help():
    poly = entries(C.engine_entries, "strata-poly-help.txt")
    assert {"--max-context", "--tail-skip", "--vram-reserve-mib", "--vram-pool"} <= set(poly)
    assert poly["--max-context"].suffix == " = " and poly["--vram-pool"].suffix == ""  # a switch takes no value
    strata = entries(C.engine_entries, "strata-help.txt")
    assert {"--pack", "--max-context", "--kv"} <= set(strata)
    assert strata["--ple-io"].values == ("direct", "mmap", "ram")


def test_unreadable_binary_gives_nothing(tmp_path):
    assert C.llama_entries(tmp_path / "missing") == [] and C.engine_entries(None) == []


@pytest.fixture
def fake_polystrata(tmp_path):
    serve = tmp_path / "serve"
    serve.mkdir()
    (serve / "runconfig.py").write_text(
        'EDITABLE = [\n'
        '    ("sampling.top_k", ("sampling", "1..64"), "Default top_k"),\n'
        '    ("drop_oldest", "bool", "Drop oldest turns"),\n'
        '    ("effort_position", ("enum", ["start", "end"]), "Where effort goes"),\n'
        '    ("vram_reserve_mib", ("arg", "--vram-reserve-mib"), "an engine flag"),\n'
        ']\n'
    )
    (serve / "server.py").write_text(
        'a = cfg.get("drop_oldest")\nb = cfg["secret_knob"]\nc = config.get("host", "x")\nd = cfg.get("sampling")\n'
    )
    (serve / "test_server.py").write_text('cfg.get("from_a_test")\n')
    return tmp_path


def test_documented_keys(fake_polystrata):
    root = C.polystrata_root(fake_polystrata)
    keys = {e.name: e for e in C.documented_keys(root)}
    assert set(keys) == {"sampling.top_k", "drop_oldest", "effort_position"}  # engine flags left to --help
    assert keys["drop_oldest"].values == ("true", "false")
    assert keys["effort_position"].values == ("start", "end")


def test_undocumented_keys_are_a_best_effort_scan(fake_polystrata):
    covered = {"sampling.top_k", "drop_oldest"}
    assert C.undocumented_keys(fake_polystrata, covered) == ["host", "secret_knob"]
    assert C.undocumented_keys(fake_polystrata, covered, skip={"host"}) == ["secret_knob"]


def test_keys_in_use():
    found = C.keys_in_use([{"--max-context": "1", "port": "8080"}, {"vision.gpu": "false", "port": "1"}])
    assert [e.name for e in found] == ["port", "vision.gpu"]


# ----- the editor -----------------------------------------------------------------------


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _spin(ms=30):
    from PySide6.QtCore import QEventLoop, QTimer

    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def test_editor_tab_completes_name_then_value(qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from vram_orchestrator.completing_edit import CompletingEdit

    ed = CompletingEdit()
    ed.set_entries([
        C.Entry("cache-type-k", "K type", " = ", ("f16", "q8_0")),
        C.Entry("cache-type-v", "V type", " = ", ("f16", "q8_0")),
        C.Entry("--vram-pool", "a switch", ""),
    ])
    ed.show()
    ed.activateWindow()
    ed.setFocus()  # as when typing in it: the completer closes its list for an editor without focus
    _spin()
    popup = ed._completer.popup()

    def key(k):
        QTest.keyClick(popup if popup.isVisible() else ed, k)
        _spin()

    QTest.keyClicks(ed, "type-v")
    key(Qt.Key_Tab)
    assert popup.isVisible() and ed._completer.completionCount() == 1  # filtered by any part of the name
    key(Qt.Key_Tab)
    assert ed.toPlainText() == "cache-type-v = " and popup.isVisible()  # values open straight away
    QTest.keyClicks(popup, "q8")
    _spin()
    key(Qt.Key_Return)
    assert ed.toPlainText() == "cache-type-v = q8_0" and not popup.isVisible()

    QTest.keyClick(ed, Qt.Key_Return)
    QTest.keyClicks(ed, "!vram")
    key(Qt.Key_Tab)
    key(Qt.Key_Tab)
    assert ed.toPlainText().splitlines()[-1] == "!--vram-pool"  # a removal gets no " = "

    QTest.keyClick(ed, Qt.Key_Return)
    key(Qt.Key_Tab)
    assert ed._completer.completionCount() == 3  # empty line: everything
    key(Qt.Key_Escape)
    assert not popup.isVisible() and "\t" not in ed.toPlainText()


def test_tooltip_table_fits_the_note(qapp):
    from PySide6.QtGui import QFont, QFontMetrics

    from vram_orchestrator.strata_tab import GAP, UNDOCUMENTED_NOTE, columns

    fm = QFontMetrics(QFont())
    width = max(fm.horizontalAdvance(line) for line in UNDOCUMENTED_NOTE)
    keys = [f"key_{'x' * (i % 9)}_{i}" for i in range(60)]
    cols = columns(keys, width, fm)
    used = sum(max(fm.horizontalAdvance(k) for k in c) for c in cols) + fm.horizontalAdvance(GAP) * (len(cols) - 1)
    assert len(cols) > 1 and used <= width
    assert [k for c in cols for k in c] == keys  # filled top to bottom, nothing lost
    assert columns([], width, fm) == []
