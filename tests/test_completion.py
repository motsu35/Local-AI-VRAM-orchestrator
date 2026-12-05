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


# ----- every key a program accepts, unknown keys, hover text ----------------------------


def keys(parse, name):
    text = (FIXTURES / name).read_text()
    orig = C.help_text
    C.help_text = lambda _b: text
    try:
        return parse("x")
    finally:
        C.help_text = orig


def test_llama_keys_take_what_the_preset_loader_takes():
    k = keys(C.llama_keys, "llama-server-help.txt")
    # long and short names, negations, environment names and preset-only keys
    for key in ("ctx-size", "c", "top-p", "no-perf", "perf", "nkvo", "LLAMA_ARG_CTX_SIZE", "LLAMA_ARG_NO_PERF",
                "load-on-startup", "stop-timeout", "version"):
        assert key in k, key
    assert k["c"] is k["ctx-size"] and k["c"].name == "ctx-size"  # a short name explains the long one
    assert k["LLAMA_ARG_CTX_SIZE"].name == "ctx-size"
    for key in ("top_p", "ctx_size", "--ctx-size", "temprature"):
        assert key not in k, key


def test_unreadable_help_judges_nothing(tmp_path):
    assert C.llama_keys(tmp_path / "missing") == {} and C.engine_flags(None) == {}


def test_engine_flags_include_short_names():
    f = keys(C.engine_flags, "strata-poly-help.txt")
    assert "--max-context" in f and f["--max-context"].name == "--max-context"
    assert "--vram-pool" in f and not any(not k.startswith("-") for k in f)


def test_suggest_the_key_meant():
    known = ["top-p", "top-k", "ctx-size", "temperature", "reasoning_effort"]
    assert C.suggest("top_p", known) == "top-p"
    assert C.suggest("CTX_SIZE", known) == "ctx-size"
    assert C.suggest("temprature", known) == "temperature"
    assert C.suggest("reasoning-effort", known) == "reasoning_effort"
    assert C.suggest("something-else", known) is None
    assert C.suggest("top-p", known) is None  # already right


def test_setup_keys(tmp_path):
    (tmp_path / "setup.py").write_text('X = 1\nSETUP_KEYS = frozenset({"port", "gpu", "exe"})\n')
    assert C.setup_keys(tmp_path) == {"port", "gpu", "exe"}
    assert C.setup_keys(None) == frozenset() and C.setup_keys(tmp_path / "nope") == frozenset()


def test_key_and_value_spans():
    from vram_orchestrator.completing_edit import key_span, line_key, value_span

    assert line_key("  ctx-size = 4096") == "ctx-size" and value_span("  ctx-size = 4096") == (13, 17)
    assert line_key("!sampling.top_k") == "sampling.top_k" and value_span("!sampling.top_k") is None
    assert line_key("--vram-pool") == "--vram-pool"
    assert line_key("override-tensor = exps=CPU") == "override-tensor"
    assert value_span("override-tensor = exps=CPU") == (18, 26)
    for line in ("", "   ", "; comment", "# comment", "= 3"):
        assert key_span(line) is None, line


def _formats(ed, line_no):
    block = ed.document().findBlockByNumber(line_no)
    from PySide6.QtGui import QTextCharFormat

    return [(r.start, r.length, QTextCharFormat(r.format)) for r in block.layout().formats()]


def test_editor_marks_unknown_keys_and_explains_known_ones(qapp):
    from PySide6.QtGui import QTextCharFormat

    from vram_orchestrator.completing_edit import UNKNOWN_COLOR, CompletingEdit, KeyInfo

    entry = C.Entry("top-p", "N  top-p sampling", " = ")

    def describe(key):
        if key == "top-p":
            return KeyInfo(entry, None)
        if key == "top_p":
            return KeyInfo(entry, "llama-server has no setting called top_p. Did you mean top-p?")
        return KeyInfo(None, None)

    ed = CompletingEdit()
    ed.set_describer(describe)
    ed.setPlainText("top-p = 0.9\ntop_p = 0.9\nunjudged = 1\n; top_p = 1")
    ed.resize(500, 200)
    ed.show()
    qapp.processEvents()

    assert _formats(ed, 0) == [] and _formats(ed, 2) == [] and _formats(ed, 3) == []
    [(start, length, fmt)] = _formats(ed, 1)
    assert (start, length) == (0, 5)
    assert fmt.underlineStyle() == QTextCharFormat.SpellCheckUnderline
    assert fmt.underlineColor().name() == UNKNOWN_COLOR and fmt.foreground().color().name() == UNKNOWN_COLOR

    def over(line_no, col):
        from PySide6.QtGui import QTextCursor

        c = QTextCursor(ed.document().findBlockByNumber(line_no))
        c.movePosition(QTextCursor.Right, n=col)
        r = ed.cursorRect(c)
        return ed.tooltip_at(r.center())

    assert "top-p sampling" in over(0, 2) and "<b>top-p</b>" in over(0, 2)
    tip = over(1, 2)
    assert "Did you mean top-p?" in tip and "about top-p:" in tip and "same as" not in tip
    assert over(0, 9) == ""  # the value: no help
    assert over(2, 2) == ""  # nothing known about it
    ed.set_describer(None)
    assert _formats(ed, 1) == []  # nothing judged without a describer


def test_editor_shades_benchmarked_values(qapp):
    from vram_orchestrator.completing_edit import RANGE_COLOR, CompletingEdit

    ed = CompletingEdit()
    ed.setPlainText("min-p = 0.0,0.05,0.1\ntop-k = 40")
    ed.set_shaded({"min-p": "benchmarking"})
    [(start, length, fmt)] = _formats(ed, 0)
    assert (start, length) == (8, 12) and fmt.background().color() == RANGE_COLOR
    assert _formats(ed, 1) == []
    ed.set_shaded({})
    assert _formats(ed, 0) == []
